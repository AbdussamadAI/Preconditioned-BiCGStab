#!/usr/bin/env python3
"""Phase 8 validation report for scripts/phase8_check.sbatch output.  Usage: check_p8.py results/raw/p8_check

G0  --prec none reproduces phase 7 (results/raw/p7): iters, executed, xnorm, relres_true, launches, syncs, status
C1  20 fixed standard iterations vs the host prototype (results/ref/p8_ref20_1M.csv)
C2  determinism across modes (xhash), WHILE capture status, convergence under rule R
C3  apply-only cost per iteration (two applies) vs the unpreconditioned iteration
C4  64M ilu0
"""
import csv, sys, os, collections
D = sys.argv[1] if len(sys.argv) > 1 else "results/raw/p8_check"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def rows(p):
    p = p if os.path.isabs(p) else os.path.join(ROOT, p)
    if not os.path.exists(p): return []
    with open(p) as f: return [r for r in csv.DictReader(f)]
bad = 0
def verdict(ok, msg):
    global bad
    bad += (not ok)
    print(("PASS " if ok else "FAIL ") + msg)

print("== G0 regression gate (--prec none vs phase 7)")
p7 = {}
for f in ("results/raw/p7/e1_1gpu.csv", "results/raw/p7/e2_2gpu.csv"):
    for r in rows(f):
        p7.setdefault((r["tag"], r["N"], r["gpus"], r["comm"], r["mode"], r["K"]), r)
keys = ("iters", "executed", "xnorm", "relres_true", "launches", "syncs", "status")
n = 0
for r in rows(os.path.join(D, "g0.csv")):
    k = (r["tag"], r["N"], r["gpus"], r["comm"], r["mode"], r["K"])
    if r["rep"] != "0" or k not in p7: continue
    q = p7[k]; diff = [c for c in keys if r[c] != q[c]]
    n += 1
    if diff: verdict(False, f"{k}: " + ", ".join(f"{c} {q[c]} -> {r[c]}" for c in diff))
verdict(n > 0, f"G0: {n} configurations compared with phase 7")
hs = collections.defaultdict(set)
for r in rows(os.path.join(D, "g0.csv")):
    if r["status"] == "ok": hs[(r["N"], r["gpus"])].add(r["xhash"])
for k, v in sorted(hs.items()): verdict(len(v) == 1, f"G0/D4: N={k[0]} gpus={k[1]}: {len(v)} distinct x across modes and comms")

print("\n== C1 short fixed runs vs host prototype (k = 2 and 5 standard iterations)")
# The non-converging iterations amplify rounding: a 1e-15 perturbation of b grows to 1e-7 at k = 5 and 1e-2..2e-1
# at k = 20 (scripts/p8_proto/sens.py). So iterates are compared at k = 2 (tol 1e-9) and k = 5 (tol 1e-4); the
# 20-iteration rows (c1_fixed20.csv) are listed for information only.
ref = {(r["prec"], r["gpus"], r["k"]): float(r["xnorm"]) for r in rows("results/ref/p8_ref_short_1M.csv")}
alias = {"jacobi-nf": "jacobi", "ilu0-seq": "ilu0"}
tol = {"2": 1e-9, "5": 1e-4}
n = 0
for r in rows(os.path.join(D, "c1_short.csv")):
    q = ref.get((alias.get(r["prec"], r["prec"]), r["gpus"], r["executed"]))
    if q is None: continue
    d = abs(float(r["xnorm"]) - q) / q; n += 1
    verdict(d < tol[r["executed"]], f"{r['prec']:9s} gpus={r['gpus']} k={r['executed']}: ||x|| {r['xnorm']} (ref {q:.6f}, rel {d:.1e})")
verdict(n > 0, f"C1: {n} short runs compared")
ref20 = {(r["prec"], r["gpus"]): r for r in rows("results/ref/p8_ref20_1M.csv")}
print("   info, k = 20 (rounding-dominated except ilu0):")
for r in rows(os.path.join(D, "c1_fixed20.csv")):
    q = ref20.get((alias.get(r["prec"], r["prec"]), r["gpus"]))
    if q: print(f"   {r['prec']:9s} gpus={r['gpus']}: ||x|| {r['xnorm']} (prototype {q['xnorm20']})")

print("\n== C2 solves under rule R: determinism (D4), capture (D5), convergence")
grp = collections.defaultdict(list)
for r in rows(os.path.join(D, "c2_solve.csv")):
    grp[(r["prec"], r["gpus"], r["comm"])].append(r)
for (pc, g, cm), rs in grp.items():
    seen = collections.OrderedDict()
    for r in rs: seen.setdefault(f"{r['mode']}:{r['K']}", r)
    okh = {r["xhash"] for r in seen.values() if r["status"] not in ("unsupported",)}
    st = " ".join(f"{m}={r['status']}" for m, r in seen.items())
    r0 = next(iter(seen.values()))
    verdict(len(okh) <= 1, f"{pc:9s} gpus={g} {cm:4s}: kR={r0['kR']} kP={r0['kP']} iters={r0['iters']} relres_true={r0['relres_true']} "
            f"relres_rec={r0['relres_rec']} | {len(okh)} distinct x | {st}")

print("\n== C3 apply-only: microseconds per iteration (= two M^-1 applies)")
for r in rows(os.path.join(D, "c3_apply.csv")):
    if r["rep"] == "0": print(f"   {r['prec']:9s} {r['mode']}:{r['K']:3s}  {float(r['us_per_iter']):10.1f} us   setup {r['setup_ms']} ms  mem {r['pmem_mb']} MB")

print("\n== C4 64M")
for r in rows(os.path.join(D, "c4_64M.csv")):
    print(f"   gpus={r['gpus']} {r['mode']}:{r['K']} status={r['status']} kR={r['kR']} relres_true={r['relres_true']} "
          f"time={r['time_ms']} ms setup={r['setup_ms']} ms mem={r['pmem_mb']} MB xnorm={r['xnorm']}")
print(f"\n{bad} check(s) failed")
sys.exit(1 if bad else 0)
