#!/usr/bin/env python3
"""Table 8-style NVTX breakdown from nsys sqlite exports.

Usage: nvtx_breakdown.py file1.sqlite [file2.sqlite ...] > table8.csv

Columns (seconds), mapped from the NVTX range names in bicgstab_clean.cu:
  init         'cuda init'
  cudamem      'cuda memory allocation and deallocation'
  cublas       sum of 'cublas' ranges (paper's "cuBlas Calls")
  cublas_first first 'cublas' range = cublasCreate (one-off library init)
  spmv         sum of 'mat_vec_hepta_cuda' (paper's "Matrix Vector Multiple")
  overall      outer 'bicgstab_hepta_cuda[streams]' range. Caveat: the solver's
               loop `break` skips one nvtxRangePop, so this range is left open
               and nsys closes it at process exit -> it includes teardown.
  cpu_spmv     sum of 'mat_vec_hepta' (sequential CPU SpMV; seq-enabled builds only)
  cpu_overall  outer 'bicgstab_hepta' range (seq-enabled builds only)
Streams builds prefix ranges with 'cudastreams: '; the prefix is stripped.
"""
import os
import re
import sqlite3
import sys

COLS = ["init", "cudamem", "cublas", "cublas_first", "spmv", "overall", "cpu_spmv", "cpu_overall"]


def breakdown(path):
    db = sqlite3.connect(path)
    rows = db.execute(
        "SELECT COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)), start, end "
        "FROM NVTX_EVENTS WHERE eventType = 59 ORDER BY start").fetchall()
    out = dict.fromkeys(COLS, 0.0)
    seen_cublas = False
    for name, s, e in rows:
        if name is None or e is None:
            continue
        name = name.replace("cudastreams: ", "")
        d = (e - s) / 1e9
        if name == "cuda init":
            out["init"] += d
        elif name == "cuda memory allocation and deallocation":
            out["cudamem"] += d
        elif name == "cublas":
            out["cublas"] += d
            if not seen_cublas:
                out["cublas_first"], seen_cublas = d, True
        elif name == "mat_vec_hepta_cuda":
            out["spmv"] += d
        elif name.startswith("bicgstab_hepta_cuda"):
            out["overall"] += d
        elif name == "mat_vec_hepta":
            out["cpu_spmv"] += d
        elif name == "bicgstab_hepta":
            out["cpu_overall"] += d
    return out


if __name__ == "__main__":
    print("file,variant,N_M," + ",".join(COLS))
    for p in sys.argv[1:]:
        base = os.path.basename(p).replace(".sqlite", "")
        m = re.match(r"(.+)_(\d+)M$", base)
        variant, n = (m.group(1), m.group(2)) if m else (base, "")
        r = breakdown(p)
        print(f"{base},{variant},{n}," + ",".join(f"{r[c]:.4f}" for c in COLS))
