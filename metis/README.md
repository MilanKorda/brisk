# METIS (bundled)

METIS 5.2.1 (George Karypis and the University of Minnesota, release tag v5.2.1, commit f5ae915a84d3bbf1508b529af90292dd7085b9ec of
https://github.com/KarypisLab/METIS) with GKlib (commit 8bd6bad750b2b0d90800c632cf18e8ee93ad72d7 of https://github.com/KarypisLab/GKlib,
the one packagers pair with METIS 5.2.1), both under the Apache License 2.0 (`LICENSE`, `GKlib/LICENSE.txt`). Only the library's sources
are kept: `libmetis/`, `include/metis.h` and GKlib's top-level sources; no programs, tests or build files. Since 17 November 2026
only the part that BRISK's one call, `METIS_NodeND`, reaches is kept (below).

BRISK uses METIS's nested dissection (`METIS_NodeND`) as a fill-reducing order of its sparse Cholesky factorizations, next to AMD (`amd/`)
and its own dissection (`nd.c`). It is built with 32-bit indices and reals (`-DIDXTYPEWIDTH=32 -DREALTYPEWIDTH=32`) by the Makefile
(`METIS ?= 1`; `make METIS=0` builds without it). Every change made for BRISK is listed here.

Changes for BRISK (13 November 2026, the SOCP developer):
- `GKlib/random.c`: the random generator's state (`mt`, `mti`) per thread (`__thread`).
- `libmetis/ometis.c`: `BRISK_METIS_SetThreads(nt)`. With nt >= 1, `METIS_NodeND` orders the two halves of each separator in parallel
  (OpenMP tasks, when both have more than 5,000 vertices; each task with its own copy of the control structure and its workspace),
  reseeds the random numbers at each step of the recursion from its own subgraph (its last position in the order, its vertices and
  edges), so that the order is the same at any number of threads, and does not set up GKlib's memory tracking (a graph may be freed by
  another thread than the one that allocated it). Without the call (nt = 0) METIS behaves as released.
- `Makefile`: `-DUSE_GKRAND`, so that every random number comes from GKlib's generator (by default `gk_randint32` calls the C
  library's `rand()`, shared by all threads and not seeded by METIS); and each task's copy of the control structure has its own
  arrays that the ordering writes (`maxvwgt`, `ubfactors`, `tpwgts`, `pijbm`).
- Measured (one thread against four, the same order bit for bit): db-joint-soerensen's normal equations (SOCP, 791,903 vertices)
  7.34e8 flops of the factor, 7.4 s -> 2.5 s; rail02's (LP) 1.17 -> 0.53 s; small graphs unchanged (the halves below 5,000 vertices
  run as one task).

Cut to what BRISK uses (17 November 2026, the SOCP developer, at the owner's request: "I do not support adding 37000 lines of METIS"):
- BRISK calls one function of METIS, `METIS_NodeND` (and `METIS_SetDefaultOptions` beside it). Every function it can reach was found
  by the linker: BRISK linked with each METIS function in its own section, inlining off, unused sections dropped (with OpenMP and
  without). The kept set was then closed over the references in the kept functions' bodies, read after preprocessing (so the code
  that GKlib's macros generate counts) and in their source outside assertions (other platforms' branches), and over GKlib's
  generator lines (`GK_MK...(...)`: one is kept when any function it generates is kept). Every other function definition, generator
  line, prototype and renaming macro was removed, and 32 source files and four headers with nothing left (regular expressions,
  command-line options, the second priority queue, the array-to-CSR template; the regular-expression block of `GKlib.h` with them).
  The kept code itself is unchanged, character for character.
- Size: the `.c` files 37,022 -> 7,368 lines (60 -> 28 files), the headers 5,557 -> 4,100 lines.
- Every build of BRISK compiles METIS with `-DNDEBUG` (the Makefile and `matlab/build_brisk_mex.m`); METIS's debugging checks, which
  run only without it, are among what was removed.
- Checked: the same orders, bit for bit, as the full METIS on 288 cases (2D and 3D grids, random graphs of mean degree 6 and 24, paths
  with dense rows, disjoint grids with isolated vertices, dense graphs, trees with long chains; 9 to 250,000 vertices; with BRISK's
  options and with none; on 0, 1 and 4 threads: `tools/metis_cut/order_test.c`), and the same solver output on SOCP, LP and SDP files
  (`bench/socp_1116/metis_cut_check.txt`).
- To redo the cut from a fresh METIS: `tools/metis_cut/trim.py` (functions and generator lines; it needs the list of reached
  functions, made as described above) and `tools/metis_cut/prune_h.py` (the headers).
