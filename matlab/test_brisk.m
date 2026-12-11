function test_brisk()
%TEST_BRISK  Checks of the BRISK MATLAB interface (runs in MATLAB and GNU Octave).
%   Run after build_brisk_mex. Every check prints PASS or raises an error.
here = fileparts(mfilename('fullpath'));
ex1 = fullfile(here, 'examples', 'example1.dat-s');
ex2 = fullfile(here, 'examples', 'example2.dat-s');
nfail = 0;
% (31 October 2026) the thread count of a fresh session's solve, for the check at the end that these tests (several
% of which set threads = 1) leave later solves as they found them
thr_file = fullfile(here, '..', 'examples', 'theta3.dat-s');
nt_fresh = log_threads(thr_file, struct('verbose', 1));

% ---- 1. SDPA file ------------------------------------------------------------------
[objVal, x, X, Y, INFO] = brisk_sdpa(ex1);
[m, bs, c, F] = read_sdpa_cells(ex1);
nfail = nfail + check('file input: status', strcmp(INFO.status, 'OPTIMAL'));
nfail = nfail + check('file input: SDPA manual value -41.9', abs(objVal(1) + 41.9) < 1e-6 && abs(objVal(2) + 41.9) < 1e-6);
nfail = nfail + check('file input: X = sum F_i x_i - F_0', relres_sdpa(bs, F, x, X) < 1e-8);
nfail = nfail + check('file input: F_i . Y = c_i', norm(dotFY(bs, F, Y) - c) / (1 + norm(c)) < 1e-7);

% ---- 2. SDPA-M data (cell F) and triplets agree with the file --------------------------
[o2f, x2f] = brisk_sdpa(ex2);
[m, bs, c, F, T] = read_sdpa_cells(ex2);
[o2c, x2c, X2c, Y2c, I2c] = brisk_sdpa(m, numel(bs), bs, c, F);
[o2t, x2t] = brisk_sdpa(m, numel(bs), bs, c, T);
nfail = nfail + check('SDPA-M cells: same value as the file', abs(o2c(1) - o2f(1)) < 1e-7 * (1 + abs(o2f(1))));
nfail = nfail + check('SDPA triplets: same value as the file', abs(o2t(1) - o2f(1)) < 1e-7 * (1 + abs(o2f(1))));
nfail = nfail + check('SDPA-M: same x as the file', norm(x2c - x2f) < 1e-5 * (1 + norm(x2f)) && norm(x2t - x2f) < 1e-5 * (1 + norm(x2f)));
nfail = nfail + check('SDPA-M: LP block returned as a vector', isvector(Y2c{3}) && numel(Y2c{3}) == 2 && all(Y2c{3} >= -1e-9));
nfail = nfail + check('SDPA-M: primal/dual value agree', abs(o2c(1) - o2c(2)) < 1e-6 * (1 + abs(o2c(1))) && max(abs(I2c.dimacs)) < 1e-6);

% ---- 3. SeDuMi form of example 2: min <C,X>, <A_i,X> = b_i ------------------------------
[A, b, cs, K] = sdpa2sedumi(m, bs, c, F);
[xs, ys, is] = brisk_sedumi(A, b, cs, K);
nfail = nfail + check('SeDuMi: example 2 value (= -F_0.Y of SDPA)', abs(is.pobj + o2f(2)) < 1e-6 * (1 + abs(o2f(2))));
nfail = nfail + check('SeDuMi: numerr = 0', is.numerr == 0 && is.pinf == 0 && is.dinf == 0);
nfail = nfail + check('SeDuMi: A x = b', norm(A * xs - b) / (1 + norm(b)) < 1e-8);
nfail = nfail + check('SeDuMi: y = -x of SDPA', norm(ys + x2f) < 1e-5 * (1 + norm(x2f)));

% ---- 4. SeDuMi with free, nonnegative, 1x1 and PSD blocks (random, strictly feasible) ---
rng_seed(7);
K = struct('f', 3, 'l', 4, 's', [1 3 5]);
N = K.f + K.l + sum(K.s .^ 2);
m = 20;
A = sprandn(m, N, 0.4);
A(:, 1:K.f) = randn(m, K.f);
x0 = interior_point(K, 1);
b = A * x0;
y0 = randn(m, 1);
z0 = interior_point(K, 0);           % zero on the free part
c = A' * y0 + z0;
[x, y, info, z] = brisk_sedumi(A, b, c, K, struct('acc', 'high'));
nfail = nfail + check('SeDuMi mixed cone: status', info.numerr == 0);
nfail = nfail + check('SeDuMi mixed cone: A x = b', norm(A * x - b) / (1 + norm(b)) < 1e-9);
nfail = nfail + check('SeDuMi mixed cone: gap', abs(c' * x - b' * y) / (1 + abs(b' * y)) < 1e-8);
nfail = nfail + check('SeDuMi mixed cone: z = c - A''y in K', cone_min(K, z, 0) > -1e-8 && norm(z(1:K.f)) < 1e-7 * (1 + norm(c)));
nfail = nfail + check('SeDuMi mixed cone: x in K', cone_min(K, x, 1) > -1e-8);
nfail = nfail + check('SeDuMi mixed cone: transposed A accepted', abs(brisk_obj(A', b, c, K) - c' * x) < 1e-7 * (1 + abs(c' * x)));

% ---- 5. options and errors -------------------------------------------------------------
[~, ~, ~, ~, Ih] = brisk_sdpa(ex2, struct('acc', 'high'));
nfail = nfail + check('opts.acc = high: DIMACS errors <= 1e-9', max(abs(Ih.dimacs)) <= 1e-9);
ok = false;
try
    brisk_sdpa(ex2, struct('args', '-nosuchoption'));
catch err
    ok = ~isempty(strfind(err.identifier, 'brisk')); %#ok<STREMP>
end
nfail = nfail + check('an invalid option raises an error (and MATLAB keeps running)', ok);
% second-order cones (K.q, K.r): the SOCP solver, the semidefinite solver (mixed), high precision
Kq = struct('f', 2, 'l', 3, 'q', [4 3], 'r', 4);
Aq = sprandn(5, 16, 0.6);
pt = @() [3; 0.5 * randn(3, 1); 2; 0.5 * randn(2, 1); 1; 1; 0.3 * randn(2, 1)];
xq = [randn(2, 1); rand(3, 1) + 0.1; pt()]; zq = [zeros(2, 1); rand(3, 1) + 0.1; pt()];
bq = Aq * xq; cq = Aq' * randn(5, 1) + zq;
[x, y, info, z] = brisk_sedumi(Aq, bq, cq, Kq, struct('verbose', 0));
nfail = nfail + check('SeDuMi second-order cone program (K.q, K.r): SOCP solver', strcmp(info.status, 'OPTIMAL') && ...
    norm(Aq * x - bq) < 1e-7 * (1 + norm(bq)) && abs(info.pobj - info.dobj) < 1e-7 * (1 + abs(info.pobj)) && ...
    x(6) >= norm(x(7:9)) - 1e-8 && 2 * x(13) * x(14) >= norm(x(15:16))^2 - 1e-8 && norm(z - (cq - Aq' * y)) < 1e-6 * (1 + norm(cq)));    % z is the solver's slack (in K); c - A'y up to the dual residual
pq = info.pobj;
[~, ~, info] = brisk_sedumi(Aq, bq, cq, Kq, struct('verbose', 0, 'socpsolver', 0));
nfail = nfail + check('the same through the semidefinite solver (socpsolver = 0)', info.numerr <= 1 && abs(info.pobj - pq) < 1e-6 * (1 + abs(pq)));
[~, ~, info] = brisk_sedumi(Aq, bq, cq, Kq, struct('verbose', 0, 'prec', 'dd'));
nfail = nfail + check('the same in double-double', strcmp(info.status, 'OPTIMAL') && max(abs(info.dimacs)) < 1e-18 && abs(info.pobj - pq) < 1e-7 * (1 + abs(pq)));
Km = Kq; Km.s = 3;
Sx = randn(3); Sx = Sx * Sx' + eye(3); Sz = randn(3); Sz = Sz * Sz' + eye(3);
Am = [Aq, sprandn(5, 9, 0.5)]; bm = Am * [xq; Sx(:)]; cm = Am' * randn(5, 1) + [zq; Sz(:)];
[x, ~, info] = brisk_sedumi(Am, bm, cm, Km, struct('verbose', 0));
nfail = nfail + check('SeDuMi second-order cones with a PSD block', info.numerr <= 1 && norm(Am * x - bm) < 1e-6 * (1 + norm(bm)) && ...
    abs(info.pobj - info.dobj) < 1e-6 * (1 + abs(info.pobj)) && x(6) >= norm(x(7:9)) - 1e-7 && min(eig(reshape(x(17:25), 3, 3))) > -1e-7);
[xu, ~, info] = brisk_sedumi(sparse([0 1 0]), 0, [1; 0; 2], struct('q', 3), struct('verbose', 0));   % x2 = 0 on the cone, min x1 + 2 x3: unbounded along (1, 0, -1)
nfail = nfail + check('an unbounded second-order cone program is reported (dinf)', info.dinf == 1);
% (8 December 2026) the certificates: the MEX gives them apart from the points (info.brisk.ray, farkas_y), brisk_sedumi in x and y as SeDuMi
nfail = nfail + check('dinf: x is the ray (c''x < 0, A x = 0, x in the cone)', info.brisk.primal_kind == 2 && xu(1) + 2 * xu(3) < 0 && ...
    abs(xu(2)) <= 1e-9 * abs(xu(1)) && xu(1) >= norm(xu(2:3)) - 1e-9 && isequal(info.brisk.ray, xu));
[~, yp, info] = brisk_sedumi(sparse([1 0 0]), -1, [1; 0; 0], struct('q', 3), struct('verbose', 0));    % x1 = -1 on the cone: infeasible
nfail = nfail + check('pinf: y is the Farkas certificate (b''y > 0, -A''y in the cone)', info.pinf == 1 && info.brisk.dual_kind == 2 && ...
    -yp(1) > 0 && isequal(info.brisk.farkas_y, yp) && isnan(info.brisk.dobj));
ok = false;
try
    brisk_sedumi(Aq, bq, cq, struct('f', 2, 'l', 3, 'q', [4 4], 'r', 4));
catch err
    ok = ~isempty(strfind(err.identifier, 'brisk')); %#ok<STREMP>
end
nfail = nfail + check('a K that does not match A is rejected', ok);
[~, ~, ~, ~, I3] = brisk_sdpa(ex1);
nfail = nfail + check('a second solve in the same session works', strcmp(I3.status, 'OPTIMAL'));

% ---- bound mode, certification, re-solve and cause fields ---------------------
% BRISK's (P) of example 1 has the optimal value 41.9 (the SDPA value is -41.9)
[ob, xb, Xb, Yb, Ib] = brisk_sdpa(ex1, struct('bound', 'd', 'certify', true));
nfail = nfail + check('bound d: side, validity, certified', strcmp(Ib.bound.side, 'd') && Ib.bound.valid >= 1 && Ib.bound.certified == 1);
nfail = nfail + check('bound d: rigorous lower bound <= 41.9', Ib.bound.rigorous <= 41.9 + 1e-9 && Ib.bound.rigorous > 41.9 - 1e-5);
[ob, xb, Xb, Yb, Ib] = brisk_sdpa(ex1, struct('bound', 'p', 'certify', true));
nfail = nfail + check('bound p: rigorous upper bound >= 41.9', strcmp(Ib.bound.side, 'p') && Ib.bound.certified == 1 && Ib.bound.rigorous >= 41.9 - 1e-9 && Ib.bound.rigorous < 41.9 + 1e-5);
[ob, xb, Xb, Yb, Ib] = brisk_sdpa(ex1, struct('bound', 'p'));
nfail = nfail + check('a bound is always checked rigorously', Ib.bound.certified == 1 && isfinite(Ib.bound.rigorous));
[ob, xb, Xb, Yb, Ib] = brisk_sdpa(ex1, struct('bound', 'pd'));
nfail = nfail + check('bound pd: both sides certified, bracketing 41.9, certificates returned', ...
    isfield(Ib.bounds, 'p') && isfield(Ib.bounds, 'd') && Ib.bounds.p.certified == 1 && Ib.bounds.d.certified == 1 && ...
    Ib.bounds.d.rigorous <= 41.9 + 1e-9 && Ib.bounds.p.rigorous >= 41.9 - 1e-9 && iscell(Ib.bounds.p.X) && ~isempty(Ib.bounds.d.y));
[ob0, xb0, Xb0, Yb0, Ib0] = brisk_sdpa(ex1, struct());
nfail = nfail + check('without opts.bound: no side evaluated; with it the solution is the solve''s own', ...
    isempty(fieldnames(Ib0.bounds)) && norm(xb - xb0) <= 1e-6 * (1 + norm(xb0)));
nfail = nfail + check('info.resolves and info.cause present', isfield(Ib, 'resolves') && isfield(Ib, 'cause') && Ib.resolves.n >= 0);
[m2, bs2, c2, F2] = read_sdpa_cells(ex2);
[A2, b2, cs2, K2] = sdpa2sedumi(m2, bs2, c2, F2);
[xs2, ys2, is2] = brisk_sedumi(A2, b2, cs2, K2, struct('bound', 'sos'));
nfail = nfail + check('brisk_sedumi accepts opts.bound = ''sos''', is2.numerr <= 1);
nfail = nfail + check('brisk_sedumi: the certificate x of bound p (c''x is its value)', isfield(is2.brisk.bounds, 'p') && ...
    numel(is2.brisk.bounds.p.x) == numel(cs2) && abs(cs2' * is2.brisk.bounds.p.x - is2.brisk.bounds.p.value) <= 1e-8 * (1 + abs(is2.brisk.bounds.p.value)));

% ---- every command-line option through opts ----------------------------------------
a = brisk_opts2args(struct('chordal', 0, 'nohsd', true, 'nofr', false, 'certify', true, 'dir', 'nt', 'fomstart_x', 'x.txt'));
nfail = nfail + check('opts -> args: numbers, flags, strings, underscore = dash', ...
    isequal(a, {'-q', '-silent', '-chordal', '0', '-nohsd', '-certify', '-dir', 'nt', '-fomstart-x', 'x.txt'}));
% 1.3.2: the commands name themselves to the solver, and the advice at the end of the log is
% written as fields of their options; a SeDuMi problem with one row (find(A) returned rows)
a = brisk_opts2args(struct('verbose', 1), 'brisk_sdpa');
nfail = nfail + check('opts -> args: the calling command', isequal(a, {'-caller', 'matlab:brisk_sdpa'}));
out = evalc('brisk_sdpa(ex1, struct(''verbose'', 2));');   % (the advice after OPTIMAL: the diagnosis, verbose 2, ISSUES 725)
has = @(t) ~isempty(strfind(out, t));
nfail = nfail + check('log: the advice in MATLAB syntax (accuracy, precision, bound)', ...
    has('in the options of brisk_sdpa(..., opts)') && has('opts.acc = ''high''') && has('opts.prec = ''dd''') && ...
    has('opts.bound = ''d''') && ~has('opts.certify = true'));   % (a bound is always checked rigorously)
[x1, y1, i1] = brisk_sedumi(sparse([1 0 0 1]), 1, [2; 0; 0; 2], struct('s', 2));
nfail = nfail + check('brisk_sedumi: one constraint (min 2 tr X, tr X = 1)', i1.numerr <= 1 && abs([2 0 0 2] * x1 - 2) < 1e-6 && abs(y1 - 2) < 1e-6);
% a max-cut-type SDP on a path (tridiagonal, chordal pattern): chordal decomposition auto / off / forced
n = 120; Tm = zeros(0, 5);
for k = 1:n
    Tm(end + 1, :) = [0 1 k k -0.25 * (1 + (k > 1 && k < n))]; %#ok<AGROW>
    if k < n, Tm(end + 1, :) = [0 1 k k + 1 0.25]; end %#ok<AGROW>
end
for k = 1:n, Tm(end + 1, :) = [k 1 k k 1]; end %#ok<AGROW>
ok = true; vals = zeros(1, 3); cs = [-1 0 1];
for q = 1:3
    o = struct('verbose', 1, 'chordal', cs(q), 'threads', 1);
    txt = evalc('[ov, ~, ~, ~, inf_] = brisk_sdpa(n, 1, n, ones(n, 1), Tm, o);');
    vals(q) = ov(1);
    ok = ok && strcmp(inf_.status, 'OPTIMAL') && (~isempty(strfind(txt, 'split into cliques')) == (cs(q) ~= 0));   % (the Summary's step: applied; ISSUES 725)
end
nfail = nfail + check('opts.chordal = -1 / 0 / 1 reaches the solver (auto, off, forced)', ok && max(abs(vals - vals(1))) < 1e-6 * (1 + abs(vals(1))));
% returnx = 0 on a chordal problem: Y (BRISK's X) is not formed, its blocks are empty
ws = warning('off', 'brisk:nox');
[~, ~, ~, Yn, in0] = brisk_sdpa(n, 1, n, ones(n, 1), Tm, struct('chordal', 1, 'returnx', 0, 'threads', 1));
[~, ~, ~, Yy, in1] = brisk_sdpa(n, 1, n, ones(n, 1), Tm, struct('chordal', 1, 'returnx', 1, 'threads', 1));
warning(ws);
nfail = nfail + check('opts.returnx = 0: no Y on a chordal problem (empty block, have_x = 0); 1: Y returned', ...
    strcmp(in0.status, 'OPTIMAL') && in0.have_x == 0 && isempty(Yn{1}) && in1.have_x == 1 && isequal(size(Yy{1}), [n n]));
o = struct('nohsd', 1, 'sym', false, 'dualize', 0, 'freeelim', 0, 'maxit', 50);
[ov, ~, ~, ~, inf_] = brisk_sdpa(ex1, o);
nfail = nfail + check('opts: flags as 1, sym false, further numeric options', strcmp(inf_.status, 'OPTIMAL') && abs(ov(1) + 41.9) < 1e-6);
try
    brisk_sdpa(ex1, struct('nosuchoption', 1)); thrown = false;
catch
    thrown = true;
end
nfail = nfail + check('opts: an unknown option is an error', thrown);
% high precision: the errors are those of the working precision, the result comes back in doubles
[ovq, ~, ~, ~, inq] = brisk_sdpa(ex1, struct('prec', 'qd'));
nfail = nfail + check('opts.prec: quad-double solve (errors below 1e-40, value -41.9)', ...
    strcmp(inq.status, 'OPTIMAL') && max(abs(inq.dimacs)) < 1e-40 && abs(ovq(1) + 41.9) < 1e-12);
% the *-algebra symmetry reduction (hidden symmetry under a random orthogonal basis)
hs = fullfile(here, '..', 'examples', 'hidden_symmetry23.dat-s');
txt1 = evalc('[ov1, ~, ~, ~, i1] = brisk_sdpa(hs, struct(''verbose'', 2, ''threads'', 1));');   % (the presolve's lines: verbose 2)
txt0 = evalc('[ov0, ~, ~, ~, i0] = brisk_sdpa(hs, struct(''verbose'', 2, ''threads'', 1, ''symalg'', 0));');
nfail = nfail + check('opts.symalg: the algebra symmetry on by default, off with 0, same objective', ...
    strcmp(i1.status, 'OPTIMAL') && strcmp(i0.status, 'OPTIMAL') && ~isempty(strfind(txt1, '23 -> 5 3(x2) 4(x3)')) ...
    && isempty(strfind(txt0, 'algebra symmetry')) && abs(ov1(1) - ov0(1)) < 1e-7 * (1 + abs(ov0(1))));
try
    brisk_sdpa(ex1, struct('y', 'out.txt')); thrown = false;
catch
    thrown = true;
end
nfail = nfail + check('opts: output files are refused (the solution is returned)', thrown);

% ---- LPs: brisk_lp (the path of an MPS file of the same LP) ---------------------------------------
% min -x1 - 2 x2  s.t.  x1 + x2 <= 4,  x1 + 3 x2 <= 6,  -1 <= x1 - x2 <= 3,  0 <= x1 <= 3,  x2 >= 0: x = (3, 1), -5
fl = [-1; -2]; Al = [1 1; 1 3; 1 -1]; ll = [-Inf; -Inf; -1]; ul = [4; 6; 3]; lbl = [0; 0]; ubl = [3; Inf];
[xl, il] = brisk_lp(fl, Al, ll, ul, lbl, ubl, struct('threads', 1));
nfail = nfail + check('LP: optimal', strcmp(il.status, 'OPTIMAL') && norm(xl - [3; 1]) < 1e-9 && abs(il.obj + 5) < 1e-9);
[xd, id] = brisk_lp(fl, sparse(Al), ll, ul, lbl, ubl, struct('threads', 1, 'lpmethod', 2));
nfail = nfail + check('LP: the dual simplex method''s duals, z = f - A''y, the dual value equal to the optimum', ~isempty(id.y) ...
                       && norm(id.z - (fl - Al' * id.y)) < 1e-12 && all(id.y <= 1e-9) && abs(4 * id.y(1) + 6 * id.y(2) + 3 * id.z(1) + 5) < 1e-9);
okm = true;
for meth = 1:5
    [xm, im] = brisk_lp(fl, Al, ll, ul, lbl, ubl, struct('threads', 1, 'lpmethod', meth));
    okm = okm && strcmp(im.status, 'OPTIMAL') && norm(xm - [3; 1]) < 1e-6;
end
nfail = nfail + check('LP: every method gives the optimum', okm);
[xi, ii] = brisk_lp(1, 1, 2, [], 0, 1);
[xun, iun] = brisk_lp([-1; 0], [1 -1], [], 1, [0; 0], []);
nfail = nfail + check('LP: infeasible and unbounded', ii.statuscode == 1 && iun.statuscode == 2);
nfail = nfail + check('LP: no point for a verdict, the ray apart (8 December 2026)', isempty(xi) && isempty(xun) && iun.primal_kind == 2 && ...
    iun.ray(1) > 0 && iun.ray(1) - iun.ray(2) <= 1e-9 * iun.ray(1) && isempty(iun.y) && (ii.dual_kind == 2) == ~isempty(ii.farkas_y));
thrown = false; try, brisk_lp([NaN; -2], Al, ll, ul, lbl, ubl); catch, thrown = true; end
nfail = nfail + check('LP: a NaN cost refused', thrown);

% ---- QPs: brisk_qp and BriskQpModel (re-solves from the previous active set) ----------------
% HS21: min 0.01 x1^2 + x2^2 s.t. 10 x1 - x2 >= 10, 2 <= x1 <= 50, -50 <= x2 <= 50 (the optimum x = (2, 0), 0.04)
Hq = diag([0.02, 2]); fq = [0; 0]; Aq = [10 -1]; lbq = [2; -50]; ubq = [50; 50];
[xq, iq] = brisk_qp(Hq, fq, Aq, 10, Inf, lbq, ubq);
nfail = nfail + check('QP: HS21 optimal', strcmp(iq.status, 'OPTIMAL') && norm(xq - [2; 0]) < 1e-7 && abs(iq.obj - 0.04) < 1e-9);
nfail = nfail + check('QP: the multipliers satisfy H x + f - A''y - z = 0', norm(Hq * xq + fq - Aq' * iq.y - iq.z) < 1e-8);
[xu, iu] = brisk_qp(triu(Hq), fq, sparse(Aq), 10, [], lbq, ubq, struct('qpipm', true));
nfail = nfail + check('QP: one triangle of H, the interior-point method', strcmp(iu.status, 'OPTIMAL') && norm(xu - xq) < 1e-6);
mdl = BriskQpModel(Hq, fq, Aq, 10, Inf, lbq, ubq);
[x1, i1] = mdl.solve();
mdl.set_var_bounds(1, 3, 50);
[x2, i2] = mdl.solve();
[x2c, i2c] = brisk_qp(Hq, fq, Aq, 10, Inf, [3; -50], ubq);
nfail = nfail + check('QP model: a bound changed, re-solved from the active set', norm(x1 - xq) < 1e-9 && norm(x2 - [3; 0]) < 1e-9 ...
                       && abs(i2.obj - i2c.obj) < 1e-12 && i2.iter <= 2);
mdl.set_cost([1; 0]);
mdl.set_row_bounds(1, 40, Inf);
[x3, i3] = mdl.solve();
[x3c, i3c] = brisk_qp(Hq, [1; 0], Aq, 40, Inf, [3; -50], ubq);
nfail = nfail + check('QP model: the cost and a row changed, as a cold solve', strcmp(i3.status, 'OPTIMAL') && norm(x3 - x3c) < 1e-8 ...
                       && abs(i3.obj - i3c.obj) < 1e-10);
mdl.update([0; 1], 20, [], [2; -50], []);
[x4, i4] = mdl.solve();
[x4c, i4c] = brisk_qp(Hq, [0; 1], Aq, 20, Inf, [2; -50], ubq);
nfail = nfail + check('QP model: the cost and the bounds by update, as a cold solve', strcmp(i4.status, 'OPTIMAL') && norm(x4 - x4c) < 1e-8 ...
                       && abs(i4.obj - i4c.obj) < 1e-10);
thrown = false; try, mdl.update([1; 2; 3]); catch, thrown = true; end
nfail = nfail + check('QP model: update refuses a vector of the wrong length', thrown);
h = mdl.handle; delete(mdl);
thrown = false; try, brisk_mex('qp_solve', h); catch, thrown = true; end
nfail = nfail + check('QP model: freed by delete', thrown);
% (9 December 2026) the MPC model given by its stages against brisk_qp on the same problem in all its variables
% (x_1..x_N, u_0..u_{N-1}, the slacks of the soft position bounds): two masses, 10 stages, 5 steps, both methods
dt = 0.2; Am = [1 0 dt 0; 0 1 0 dt; -2*dt dt 1 0; dt -2*dt 0 1]; Bm = [0 0; 0 0; dt 0; -dt dt];
Nm = 10; Qm = diag([1 1 0.1 0.1]); Rm = 0.1*eye(2); wm = 100;
for asm = [true false]
    mm = BriskMpcModel(Nm, 4, 2, [], struct('tol', 1e-10, 'active_set', asm));
    mm.set('A', Am); mm.set('B', Bm); mm.set('Q', Qm); mm.set('R', Rm);
    mm.set('ul', -0.5*ones(2,1)); mm.set('uu', 0.5*ones(2,1));
    mm.set('xl', [-0.8; -0.8; -Inf; -Inf]); mm.set('xu', [0.8; 0.8; Inf; Inf]);
    mm.set('zl', [wm wm wm wm 0 0]); mm.set('zu', [wm wm wm wm 0 0]);
    xm = [0.7; -0.6; 0.3; 0]; okm = true;
    for st = 1:5
        [um, im] = mm.solve(xm);
        % the problem in all its variables: z = [x_1..x_N; u_0..u_{N-1}; s]
        nX = 4*Nm; nU = 2*Nm; ns = 4*Nm; n = nX + nU + ns;
        Hz = blkdiag(kron(eye(Nm), Qm), kron(eye(Nm), Rm), zeros(ns)); fz = [zeros(nX + nU, 1); wm*ones(ns, 1)];
        Ae = zeros(nX, n); be = zeros(nX, 1);
        for k = 1:Nm
            Ae(4*k-3:4*k, 4*k-3:4*k) = eye(4); Ae(4*k-3:4*k, nX+2*k-1:nX+2*k) = -Bm;
            if k > 1, Ae(4*k-3:4*k, 4*k-7:4*k-4) = -Am; else, be(1:4) = Am*xm; end
        end
        Ai = zeros(2*Nm, n); li = zeros(2*Nm, 1); ui = li; s0 = nX + nU;
        for k = 1:Nm, for i = 1:2
            r = 2*(k-1) + i; Ai(r, 4*(k-1) + i) = 1; Ai(r, s0 + 2*r - 1) = 1; Ai(r, s0 + 2*r) = -1; li(r) = -0.8; ui(r) = 0.8;
        end, end
        lbz = [-Inf(nX, 1); -0.5*ones(nU, 1); zeros(ns, 1)]; ubz = [Inf(nX, 1); 0.5*ones(nU, 1); Inf(ns, 1)];
        [xz, iz] = brisk_qp(Hz, fz, [Ae; Ai], [be; li], [be; ui], lbz, ubz, struct('tol', 1e-10));
        okm = okm && strcmp(im.status, 'OPTIMAL') && norm(um - xz(nX+1:nX+2)) < 1e-5 && abs(im.obj - (iz.obj + 0.5*xm'*Qm*xm)) < 1e-6*(1 + abs(iz.obj)) ...
              && norm(mm.get('x', 1) - xz(1:4)) < 1e-5;
        xm = Am*xm + Bm*um + 0.05*[0; 0; 1; -1]*(-1)^st;
    end
    nfail = nfail + check(sprintf('MPC model (active_set = %d): 5 steps as brisk_qp on the problem in all its variables', asm), okm);
    % (10 December 2026) the step with one output (no info struct built) gives the same input as with two
    u1 = mm.solve(xm); [u2, i2] = mm.solve(xm);
    nfail = nfail + check(sprintf('MPC model (active_set = %d): the step without info gives the same input', asm), isequal(u1, u2) && strcmp(i2.status, 'OPTIMAL'));
    thrown = false; try, mm.set('A', eye(3)); catch, thrown = true; end
    nfail = nfail + check('MPC model: a matrix of the wrong size is refused', thrown);
    delete(mm);
end
% (10 December 2026) a value of the right number of entries in another layout is refused (a transposed matrix, a matrix
% with one row per stage, a cell entry of another shape: taken silently in the wrong order before); the accepted forms
% give the same model
mm = BriskMpcModel(5, 4, 2, 1); Bm = reshape(1:8, 4, 2); bad = { @() mm.set('B', Bm'), @() mm.set('q', ones(2, 2)), ...
    @() mm.set_stages('q', zeros(6, 4)), @() mm.set_stages('r', zeros(5, 2)), @() mm.set_stages('B', repmat({Bm'}, 1, 5)), ...
    @() mm.set_stages('q', repmat({ones(2, 2)}, 1, 6)), @() mm.set_stages('q', repmat({ones(4, 1)}, 1, 5)) };
nthrown = 0; for i = 1:numel(bad), try, bad{i}(); catch, nthrown = nthrown + 1; end; end
mm.set('A', eye(4)); mm.set('B', Bm); mm.set('Q', eye(4)); mm.set('R', eye(2)); mm.set('C', ones(1, 4)); mm.set('ul', -ones(2, 1)); mm.set('uu', ones(2, 1));
qm = reshape(0:23, 4, 6) / 10; x0m = [0.3; -0.2; 0.1; 0]; us = {};
mm.set_stages('q', qm); us{end + 1} = mm.solve(x0m);
mm.set_stages('q', qm(:)); us{end + 1} = mm.solve(x0m);
mm.set_stages('q', num2cell(qm, 1)); us{end + 1} = mm.solve(x0m);
for k = 0:5, mm.set('q', qm(:, k + 1), k); end; us{end + 1} = mm.solve(x0m);
mm.set_stages('A', repmat(eye(4), 1, 5)); us{end + 1} = mm.solve(x0m);
nfail = nfail + check('MPC model: values in another layout refused, the accepted layouts give the same steps', ...
    nthrown == numel(bad) && all(cellfun(@(u) isequal(u, us{1}), us)));
delete(mm);
% (the model chooses its method by default; the method asked for gives the same solution)
mdla = BriskQpModel(Hq, fq, Aq, 10, Inf, lbq, ubq, struct('qpas', true)); [xa1, ia1] = mdla.solve();
mdli = BriskQpModel(Hq, fq, Aq, 10, Inf, lbq, ubq, struct('qpipm', true)); [xi1, ii1] = mdli.solve();
nfail = nfail + check('QP model: the active-set method and the interior-point method asked for', strcmp(ia1.status, 'OPTIMAL') ...
                       && strcmp(ii1.status, 'OPTIMAL') && norm(xa1 - xq) < 1e-7 && norm(xi1 - xq) < 1e-6);
delete(mdla); delete(mdli);
rng_seed(7);
nq = 30; mq = 12; Mq = randn(nq); Hr = Mq' * Mq + eye(nq); fr = randn(nq, 1); Ar = sprandn(mq, nq, 0.3) + [speye(mq), sparse(mq, nq - mq)];
lr = -ones(mq, 1); ur = ones(mq, 1); ur(1:3) = lr(1:3);
[xa, ia] = brisk_qp(Hr, fr, Ar, lr, ur, -2 * ones(nq, 1), 2 * ones(nq, 1), struct('qpas', true));
[xb, ib] = brisk_qp(Hr, fr, Ar, lr, ur, -2 * ones(nq, 1), 2 * ones(nq, 1), struct('qpipm', true));
nfail = nfail + check('QP: a random QP, the two methods agree', strcmp(ia.status, 'OPTIMAL') && strcmp(ib.status, 'OPTIMAL') ...
                       && abs(ia.obj - ib.obj) < 1e-6 * (1 + abs(ia.obj)) && norm(xa - xb) < 1e-4);
[~, ii] = brisk_qp(Hq, fq, Aq, 10, Inf, [2; -50], [1; 50]);
nfail = nfail + check('QP: an infeasible QP reported', ii.statuscode == 1);
nfail = nfail + check('QP: its certificate apart from the multipliers (8 December 2026)', isempty(ii.y) && ...
    (ii.dual_kind ~= 2 || norm(ii.farkas_z + Aq' * ii.farkas_y) <= 1e-12 * (1 + norm(ii.farkas_y))));
thrown = false; try, brisk_qp(-Hq, fq, Aq, 10, Inf, lbq, ubq); catch, thrown = true; end
nfail = nfail + check('QP: a QP that is not convex is refused', thrown);
thrown = false; try, brisk_qp([1 2; 3 1], fq, Aq, 10, Inf, lbq, ubq); catch, thrown = true; end
nfail = nfail + check('QP: an H neither symmetric nor triangular is refused', thrown);
thrown = false; try, brisk_qp(Hq, fq, Aq, [10; 1], Inf, lbq, ubq); catch, thrown = true; end
nfail = nfail + check('QP: a bound vector of the wrong length is refused', thrown);
thrown = false; try, brisk_mex('qp_example.dat-s', {'-q'}); catch err, thrown = isempty(strfind(err.message, 'QP model')); end %#ok<STREMP>
nfail = nfail + check('QP: a file name beginning with qp is still a file name', thrown);
hsq = fullfile(here, '..', 'examples', 'hs21.qps');
[xq, iq] = brisk_qp(hsq);
nfail = nfail + check('QP: a QPS file (HS21) solved', iq.statuscode == 0 && abs(iq.obj + 99.96) < 1e-6 && norm(xq - [2; 0]) < 1e-6);
thrown = false; try, brisk_qp(ex1); catch err, thrown = ~isempty(strfind(err.message, 'QPS')); end %#ok<STREMP>
nfail = nfail + check('QP: a file other than QPS is refused by brisk_qp', thrown);

% ---- 6. against SeDuMi, when installed ---------------------------------------------------
if exist('sedumi', 'file') == 2 || exist('sedumi', 'file') == 3
    pars.fid = 0;
    [xd, yd] = sedumi(A, b, c, K, pars); %#ok<ASGLU>
    nfail = nfail + check('same value as SeDuMi', abs(c' * xd - c' * x) < 1e-6 * (1 + abs(c' * x)));
else
    fprintf('  (SeDuMi not on the path: comparison skipped)\n');
end

% ---- SeDuMi's own fields in brisk_sedumi (31 October 2026: pars.fid stopped the call before) ----
ps = struct('fid', 0, 'eps', 1e-9, 'maxiter', 100, 'alg', 2, 'theta', 0.25, 'beta', 0.5, 'stepdif', 2, 'w', [1 1], ...
            'bigeps', 1e-3, 'vplot', 0, 'numtol', 5e-7, 'chol', struct('skip', 1), 'cg', struct('maxiter', 49));
[m5, bs5, c5, F5] = read_sdpa_cells(ex2);
[A5, b5, cs5, K5] = sdpa2sedumi(m5, bs5, c5, F5);
x5 = brisk_sedumi(A5, b5, cs5, K5);
[xp, yp, ip] = brisk_sedumi(A5, b5, cs5, K5, ps); %#ok<ASGLU>
nfail = nfail + check('brisk_sedumi: SeDuMi''s pars (fid, eps, maxiter and its tuning fields) accepted', ip.numerr == 0 && abs(cs5(:)' * xp - cs5(:)' * x5) < 1e-6 * (1 + abs(cs5(:)' * x5)));
txtq = evalc('brisk_sedumi(A5, b5, cs5, K5, struct(''fid'', 0));'); txtl = evalc('brisk_sedumi(A5, b5, cs5, K5, struct(''fid'', 1));');
nfail = nfail + check('brisk_sedumi: fid = 0 is quiet, fid = 1 prints the log', isempty(strfind(txtq, 'Summary')) && ~isempty(strfind(txtl, 'Summary')));

% ---- the thread count: per solve (31 October 2026; until 1.6.1 these tests left later solves on one thread) ----
if ~isempty(nt_fresh)
    [nt1, txt1] = log_threads(thr_file, struct('verbose', 1, 'threads', 1));
    nfail = nfail + check('threads = 1 is the limit for that solve ("at most 1 as set by the user")', isequal(nt1, 1) && ~isempty(strfind(txt1, '(at most 1 as set by the user)')));
    [nt2, txt2] = log_threads(thr_file, struct('verbose', 1));
    % (the automatic count can be lower than the fresh one when other processes keep cores busy, never one held over:
    % not "forced", and not stuck at one thread when the fresh session had more)
    nfail = nfail + check('a later solve without threads starts from the automatic count again', ~isempty(nt2) && isempty(strfind(txt2, 'as set by the user')) && (nt2 > 1 || nt_fresh == 1));
    [nt3, txt3] = log_threads(thr_file, struct('verbose', 1, 'threads', 0));
    nfail = nfail + check('threads = 0 is the automatic count', ~isempty(nt3) && isempty(strfind(txt3, 'forced')) && (nt3 > 1 || nt_fresh == 1));
end

if nfail == 0
    fprintf('test_brisk: all checks passed\n');
else
    error('brisk:test', 'test_brisk: %d check(s) failed', nfail);
end
end

% ======================================================================================
function [nt, txt] = log_threads(file, opts)
% the count of the log's line "Number of threads: k" of a solve of file ([] when the file is not there)
nt = []; txt = '';
if exist(file, 'file') ~= 2, return; end
txt = evalc('brisk_sdpa(file, opts);');
t = regexp(txt, 'Number of threads: (\d+)', 'tokens', 'once');
if ~isempty(t), nt = str2double(t{1}); end
end

function f = check(name, ok)
if ok, fprintf('  PASS  %s\n', name); f = 0; else, fprintf('  FAIL  %s\n', name); f = 1; end
end

function v = brisk_obj(A, b, c, K)
[x, ~, ~] = brisk_sedumi(A, b, c, K);
v = c' * x;
end

function rng_seed(s)
if exist('OCTAVE_VERSION', 'builtin'), rand('seed', s); randn('seed', s); else, rng(s); end %#ok<RAND>
end

function x = interior_point(K, withfree)
x = [withfree * randn(K.f, 1); 1 + rand(K.l, 1)];
for n = K.s
    B = randn(n); S = B * B' + n * eye(n);
    x = [x; S(:)]; %#ok<AGROW>
end
end

function lm = cone_min(K, x, ~)
lm = inf;
o = K.f;
if K.l > 0, lm = min(lm, min(x(o + (1:K.l)))); end
o = o + K.l;
for n = K.s
    S = reshape(x(o + (1:n ^ 2)), n, n); S = (S + S') / 2;
    lm = min(lm, min(eig(S)) / max(1, norm(S, 1)));
    o = o + n ^ 2;
end
end

function [m, bs, c, F, T] = read_sdpa_cells(fname)
% a small reader of SDPA sparse files (comment lines start with " or *)
txt = fileread(fname);
lines = regexp(txt, '\r?\n', 'split');
lines = lines(~cellfun(@is_comment, lines));
tok = @(l) sscanf(regexprep(l, '[,{}()=]', ' '), '%f')';
m = tok(lines{1}); m = m(1);
nb = tok(lines{2}); nb = nb(1);
bs = tok(lines{3}); bs = bs(1:nb);
c = tok(lines{4}); c = c(1:m)';
T = cell2mat(cellfun(@(l) tok(l), lines(5:end)', 'UniformOutput', false));
T = T(:, 1:5);
F = cell(nb, m + 1);
for k = 1:nb
    n = abs(bs(k));
    for i = 0:m
        sel = T(:, 1) == i & T(:, 2) == k;
        if bs(k) < 0
            v = zeros(n, 1); v(T(sel, 3)) = T(sel, 5); F{k, i + 1} = v;
        else
            M = sparse(T(sel, 3), T(sel, 4), T(sel, 5), n, n);
            F{k, i + 1} = M + triu(M, 1)';
        end
    end
end
end

function t = is_comment(l)
l = strtrim(l);
t = isempty(l) || l(1) == '"' || l(1) == '*';
end

function r = relres_sdpa(bs, F, x, X)
r = 0; nx = 0;
for k = 1:numel(bs)
    S = -F{k, 1};
    for i = 1:numel(x), S = S + x(i) * F{k, i + 1}; end
    if bs(k) < 0, S = S(:); end
    r = r + norm(full(S) - X{k}, 'fro') ^ 2; nx = nx + norm(X{k}, 'fro') ^ 2;
end
r = sqrt(r) / (1 + sqrt(nx));
end

function v = dotFY(bs, F, Y)
m = size(F, 2) - 1; v = zeros(m, 1);
for i = 1:m
    for k = 1:numel(bs)
        if bs(k) < 0, v(i) = v(i) + F{k, i + 1}(:)' * Y{k}(:);
        else, v(i) = v(i) + sum(sum(F{k, i + 1} .* Y{k})); end
    end
end
end

function [A, b, c, K] = sdpa2sedumi(m, bs, cs, F)
% (P) min <C,X> s.t. <A_i,X> = b_i with C = -F_0, A_i = F_i, b = c_sdpa, in SeDuMi form
lp = find(bs < 0); sd = find(bs > 0);
K.l = sum(abs(bs(lp))); K.s = bs(sd);
cols = {}; c = [];
for i = 0:m
    row = [];
    for k = lp, row = [row; F{k, i + 1}(:)]; end %#ok<AGROW>
    for k = sd, M = full(F{k, i + 1}); row = [row; M(:)]; end %#ok<AGROW>
    if i == 0, c = -row; else, cols{end + 1} = row; end %#ok<AGROW>
end
A = sparse([cols{:}]');
b = cs(:);
end
