#!/bin/bash
# release_check.sh: every interface and every guard of RELEASE_CHECKS.md, on the tree it is run in (for a release: the
# unpacked user package). A release goes out only when this ends with "release_check: PASSED" (the owner, 19 October
# 2026: "We cannot afford to have public releases with interface bugs"). An interface that cannot be run (Octave or
# Julia not installed, libopenblas64-dev or clang missing) is a FAIL, not a skip: install it (tools/setup_env.sh
# --octave --julia) and run again.
#   tools/release_check.sh            all checks (about 30 minutes; Julia's MathOptInterface suite is most of it)
#   JULIA=/path/to/julia tools/release_check.sh
cd "$(dirname "$0")/.."
LOG=${LOG:-release_check.log}; : > "$LOG"
pass=(); fail=()
run() { local name=$1; shift; printf "%-44s " "$name"; if ( "$@" ) >> "$LOG" 2>&1; then echo ok; pass+=("$name"); else echo FAIL; fail+=("$name"); fi; }
have() { command -v "$1" > /dev/null 2>&1; }
JULIA=${JULIA:-$(command -v julia || ls "$HOME"/tools/julia-*/bin/julia 2>/dev/null | head -1)}
echo "release_check: $(pwd), log in $LOG"
run "build (solver, library)"                make -s brisk libbrisk
run "examples (as the public CI)"             bash -c 'for f in examples/*.dat-s examples/*.mps examples/*.cbf examples/*.mat examples/*.qps; do [ "$f" = examples/pop_wood_20.dat-s ] && continue; [ "$f" = examples/socp_touch.cbf ] && continue; ./brisk "$f" -q || { echo "$f failed"; exit 1; }; done'
run "-x, -y, -z on a CBF file (R20)"          bash -c 'd=$(mktemp -d); trap "rm -rf $d" EXIT; for f in examples/*.cbf; do ./brisk -q "$f" -x $d/x -y $d/y -z $d/z; python3 -I tools/cbf_dualcheck.py "$f" $d/x $d/y $d/z || exit 1; rm -f $d/x $d/y $d/z; done'
run "command-line suites (R1, R4)"           make hpredtest restoretest advicetest frtest bindtest timetest
run "-threads on every LP method (R11)"       bash -c 'for k in 2 3 4 5; do ./brisk examples/afiro.mps -lpmethod $k -threads 1 -v | grep -q "^Number of threads: 1" || { echo "-lpmethod $k ignores -threads"; exit 1; }; done'
run "C API (R5)"                              make capitest
run "reproducible results (R16)"              make reprotest
run "the thread count is per solve (R17)"     make threadtest
run "reproducible results under MKL (R16)"    make reprotest-mkl
run "QP solver and the readers"               make qptest readertest
run "Python and CVXPY"                        make pytest
run "MATLAB's ILP64 BLAS layer (R2, R3)"      make blas64test
run "library under AddressSanitizer (R5)"     make asantest
run "clang + bundled OpenMP (R6)"             bash -c 'have() { command -v "$1" > /dev/null; }; have clang && make omptest'
run "solver with the bundled OpenMP (R14)"    bash -c 'command -v clang > /dev/null || exit 1; d=$(mktemp -d); trap "rm -rf $d" EXIT; cp -r Makefile ./*.c ./*.h ./*.inc libbrisk.map libbrisk.exp amd metis omp tools "$d" && make -s -C "$d" clean && make -s -C "$d" -j4 OMP=bundled CC=clang brisk && "$d/brisk" examples/afiro.mps -q && "$d/brisk" examples/theta1.dat-s -q'
run "Octave: MEX build and test_brisk"        bash -c 'command -v octave-cli > /dev/null && cd matlab && octave-cli --eval "build_brisk_mex; test_brisk" | tee -a /dev/stderr | grep -q "test_brisk: all checks passed"'
run "Julia + JuMP + full MOI suite (R7)"      bash -c "[ -x '$JULIA' ] && cd julia/Brisk && BRISK_TEST_MOI=1 '$JULIA' --project=. -e 'import Pkg; Pkg.test(\"Brisk\")'"
run "MPC model and its examples (C, Python, Octave, Julia)" bash -c "make mpctest && PYTHONPATH=python python3 examples/mpc/mpc_example.py && (cd examples/mpc && octave-cli --eval \"addpath('../../matlab'); mpc_example\") && '$JULIA' -e 'import Pkg; Pkg.activate(temp=true); Pkg.develop(path=\"julia/Brisk\"); include(\"examples/mpc/mpc_example.jl\")'"
echo "passed: ${#pass[@]}, failed: ${#fail[@]}"
if [ ${#fail[@]} -gt 0 ]; then printf '  FAILED: %s\n' "${fail[@]}"; echo "release_check: FAILED (see $LOG) - no release"; exit 1; fi
echo "release_check: PASSED"
