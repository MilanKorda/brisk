#!/bin/bash
# The advice at the end of the log on the command line: how to get more accuracy and a
# guaranteed bound, in the syntax of the command line (the interfaces check their own syntax
# in their test suites). Checks that
#   1. a default solve advises -acc high, -prec dd and -bound d (a bound is always checked
#      rigorously, so -certify is not advised),
#   2. what was asked for is not advised again (-acc high, -bound d, -bound d -certify),
#   3. the high-precision solver advises the bound only, and nothing with -bound,
#   4. a linear program is advised the tolerance only,
#   5. second-order cone input gets the same advice from the SOCP solver and from the SDP
#      solver (-socpsolver 0), with one summary each,
#   6. -q prints no advice,
#   7. a solve that misses the tolerance on badly scaled blocks names -blkscale -2 (not an OPTIMAL solve, not
#      after -blkscale -2).
# usage: tools/advice_test.sh [brisk]
B=${1:-./brisk}; D=$(dirname "$0")/../examples; fail=0
has() { echo "$out" | grep -qF -- "$1"; }
chk() { # chk <name> <strings that must appear, separated by |> <strings that must not appear>
    local IFS='|' bad=""
    for s in $2; do has "$s" || bad="$bad missing '$s';"; done
    for s in $3; do has "$s" && bad="$bad unexpected '$s';"; done
    if [ -z "$bad" ]; then echo "ok   $1"; else echo "FAIL $1:$bad"; fail=1; fi
}
A="For higher accuracy:"; G="For a guaranteed bound on the optimal value"; R="For a rigorous check of the bound:"
# (31 October 2026, ISSUES 725: the default log gives no advice after an OPTIMAL result; 1 November 2026, the owner: the
#  accuracy and bound lines after an OPTIMAL result too, so that the high-precision solver is known)
out=$($B $D/truss1.dat-s -threads 1 2>&1);                 chk "default log, OPTIMAL: the accuracy and bound advice" "Status:            OPTIMAL|$A|  -prec dd |$G" ""
out=$($B $D/truss1.dat-s -threads 1 -bound d 2>&1);        chk "default log, -bound d: the bound printed" "Bound: guaranteed lower bound " "CERTIFIED|SDPA convention|certificate"
out=$($B $D/truss1.dat-s -threads 1 -v 2>&1);              chk "default: accuracy and bound (checked rigorously anyway)" "$A|  -acc high |  -prec dd |$G|  -bound d " "$R|  -certify |as keywords|set_attribute"
out=$($B $D/truss1.dat-s -threads 1 -acc high -v 2>&1);       chk "-acc high is not advised again" "$A|  -prec dd |$G" "  -acc high "
out=$($B $D/truss1.dat-s -threads 1 -bound d -v 2>&1);        chk "-bound d: no bound advice (the bound is checked anyway)" "$A" "$G|$R|  -certify |  -bound d "
out=$($B $D/truss1.dat-s -threads 1 -bound d -certify -v 2>&1); chk "-bound d -certify: no bound advice" "$A" "$G|$R"
out=$($B $D/truss1.dat-s -threads 1 -prec dd -v 2>&1);        chk "-prec dd: the bound only" "$G|  -bound d " "$A|  -certify "
out=$($B $D/truss1.dat-s -threads 1 -prec dd -bound d -v 2>&1); chk "-prec dd -bound d: nothing" "certif" "$A|$G|$R"
out=$($B $D/afiro.mps -threads 1 2>&1);                    chk "linear program, OPTIMAL: no advice in the default log (ISSUES 639)" "Status:            OPTIMAL" "$A|  -tol <t> |  -prec dd |$G"
# (8 November 2026) the interior-point method asked for: an LP below 1,000 nonzeros (afiro) goes to the dual simplex method by
# default (BRISK_LPTINYDUAL), whose basic solution needs no accuracy advice
out=$($B $D/afiro.mps -threads 1 -lpmethod 1 -v 2>&1);     chk "linear program -v: the tolerance only" "$A|  -tol <t> " "  -prec dd |$G"
# (5 November 2026, the merge for 1.6.5) the SOCP developer's check "second-order cones, OPTIMAL: no advice in the default log"
# left out: the owner decided on 1 November that the accuracy advice follows an optimal solve too, in the default log, so that
# the high-precision solver is known (CHANGES: "The default log: the accuracy advice after an optimal solve too")
out=$($B $D/soc_small.mat -threads 1 -v 2>&1);             chk "second-order cones -v, SOCP solver" "SOCP solver|$A|  -prec dd |$G" ""
[ "$(echo "$out" | grep -c '^Summary')" = 1 ] || { echo "FAIL SOCP solver: not exactly one summary"; fail=1; }
out=$($B $D/soc_small.mat -threads 1 -socpsolver 0 -v 2>&1);  chk "second-order cones, SDP solver" "$A|  -prec dd |$G" ""
[ "$(echo "$out" | grep -c '^Summary')" = 1 ] || { echo "FAIL -socpsolver 0: not exactly one summary"; fail=1; }
out=$($B $D/truss1.dat-s -threads 1 -q 2>&1);              chk "-q: no advice" "" "$A|$G"
S="The blocks are badly scaled"
out=$($B $D/control1.dat-s -threads 1 -tol 1e-13 2>&1);    chk "badly scaled blocks, tolerance missed: -blkscale -2" "$S|  -blkscale -2 |$A" ""
out=$($B $D/control1.dat-s -threads 1 2>&1);               chk "badly scaled blocks, OPTIMAL: no -blkscale advice" "" "$S"
out=$($B $D/control1.dat-s -threads 1 -tol 1e-13 -blkscale -2 2>&1); chk "-blkscale -2 is not advised again" "" "$S"
# (11 November 2026: with the SOCP solver's facial reduction off, a failed solve that shows the problem has no strictly feasible point says
#  so and gives -socpfr 1; examples/socp_touch.cbf: two balls touching in one point, bench/socp_gen/gen_socp6.py. 23 November 2026, the
#  owner: -socpfr 2 the default, the face read after a failed solve solved again by default: OPTIMAL on the face, no advice to use it;
#  the advice is checked with -socpfr 0. 11 December 2026: without facial reduction the problem has no strictly feasible point,
#  and how far the solve gets depends on the rounding: a gap of 1.3e-7 here (short of OPTIMAL, with the advice), OPTIMAL on the
#  public CI's Linux runner (Ubuntu 26.04), even at -tol 1e-8. The test checks the contract on either side: OPTIMAL gives no
#  advice; a result short of it says the problem has no strictly feasible point and gives -socpfr 1)
F="No strictly feasible point."
out=$($B $D/socp_touch.cbf -threads 1 2>&1);               chk "no strictly feasible point, the default: OPTIMAL on the face, no advice" "Status:            OPTIMAL|on a face of the feasible set" "$F|  -socpfr 1 "
out=$($B $D/socp_touch.cbf -threads 1 -socpfr 0 2>&1)
if has "Status:            OPTIMAL"; then chk "no strictly feasible point, -socpfr 0, OPTIMAL all the same: no advice" "" "$F|  -socpfr 1 "
else chk "no strictly feasible point, -socpfr 0, short of OPTIMAL: the face and -socpfr 1" "$F|  -socpfr 1 " ""; fi
out=$($B $D/socp_touch.cbf -threads 1 -socpfr 1 2>&1);     chk "-socpfr 1: OPTIMAL on the face, not advised again" "Status:            OPTIMAL|on a face of the feasible set" "$F|  -socpfr 1 "
# (26 November 2026, the owner: the depth rule undid a facial reduction and the result missed the tolerance: the advice names
#  -fr; with -fr given it does not. roa_acrobot_d6_K, SDP, about 5 s; skipped where the benchmark tree is not unpacked)
RA=$(dirname "$0")/../benchmarks/occupation_measures/inst/roa_acrobot_d6_K.dat-s
if [ -f "$RA" ]; then
out=$($B "$RA" 2>&1);     chk "the depth rule undid a facial reduction: -fr advised" "The presolve undid a facial reduction of depth|  -fr   keeps it" ""
out=$($B "$RA" -fr 2>&1); chk "-fr given: not advised again" "" "The presolve undid a facial reduction"
fi
[ $fail = 0 ] && echo "advice_test: all checks passed" || { echo "advice_test: FAILED"; exit 1; }
