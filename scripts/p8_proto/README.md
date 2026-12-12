# Phase 8 host prototype (numpy/scipy, runs on a laptop)

Used to decide the preconditioner design before any GPU code, and to produce reference values the GPU solver is
checked against. Not part of the timed results.

| File | What it does |
|---|---|
| `gen.c` | glibc `rand()` (TYPE_3) re-implementation; writes the paper's seed-10 matrix and b: `cc -O2 gen.c -o gen && ./gen 1000000 m1M.bin` (checked: `srand(1)` → 1804289383, 846930886) |
| `proto.py` | the paper's BiCGStab (accumulating SpMV, rule P) and standard BiCGStab, any right preconditioner. Reproduces the paper at 1M: k = 172, ‖x‖ = 774.110537, true relres 1.787 |
| `prec.py` | Jacobi, ILU(0) (= exact banded LU), 2-block exact LU, Neumann sweeps, both SpMV variants |
| `isai2.py` | ISAI of the LU factors |
| `ref20.py` | ‖x‖ and true relres after exactly 20 standard right-preconditioned iterations, per preconditioner, 1 and 2 GPU blocks → `results/ref/p8_ref20_1M.csv` (checked by `scripts/check_p8.py`) |
| `trtest.cpp` | host check of the banded LU and of the chunked parallel triangular solve used by `--prec ilu0` (agrees with the sequential solve to ~1e-12) |

Run order: `./gen 1000000 m1M.bin; python3 proto.py; python3 prec.py; python3 ref20.py`.
| `sens.py` | rounding sensitivity of the non-converging iterations (1e-15 change in b → 1e-7 at k=5, 1e-2..2e-1 at k=20) and the k = 2, 5 references in `results/ref/p8_ref_short_1M.csv` |
