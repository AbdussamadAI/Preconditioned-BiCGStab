#!/usr/bin/env python3
"""Kernel-concurrency analysis of an nsys sqlite export.

Usage: nsys_overlap.py trace.sqlite [more.sqlite ...]

Reports, inside the solver's iteration window:
  - kernel count, summed kernel time, GPU busy time (union of kernel intervals)
  - overlap = summed - busy (time where >=2 kernels ran concurrently)
  - GPU idle fraction over the window
  - top cross-stream overlapping kernel pairs (name@stream), which is where
    the suspected stream races (T7->T8, T14->T16, T27->T3) would show up
  - CUDA runtime API time by call (sync calls dominate if overlap is blocked)
"""
import sqlite3
import sys
from collections import Counter, defaultdict


def short(name):
    name = name.split("(")[0]
    name = name.split("<")[0]
    return name.split("::")[-1][:40]


def analyze(path):
    db = sqlite3.connect(path)
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    cols = {r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    name_col = "shortName" if "shortName" in cols else "demangledName"
    kernels = [(s, e, st, short(strings.get(n, "?")))
               for s, e, st, n in db.execute(
                   f"SELECT start, end, streamId, {name_col} FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")]
    if not kernels:
        print(f"{path}: no kernels"); return

    # Restrict to the iteration window: from the first SpMV to the last kernel.
    first_spmv = next((k[0] for k in kernels if "mat_vec" in k[3]), kernels[0][0])
    ks = [k for k in kernels if k[0] >= first_spmv]
    t0, t1 = ks[0][0], max(k[1] for k in ks)

    summed = sum(e - s for s, e, _, _ in ks)
    busy, cur_s, cur_e = 0, None, None
    for s, e, _, _ in ks:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s

    pairs = Counter()
    pair_time = defaultdict(int)
    active = []
    for s, e, st, n in ks:
        active = [a for a in active if a[1] > s]
        for as_, ae, ast, an in active:
            if ast != st:
                key = tuple(sorted([f"{an}@s{ast}", f"{n}@s{st}"]))
                pairs[key] += 1
                pair_time[key] += min(ae, e) - s
        active.append((s, e, st, n))

    per_name = defaultdict(lambda: [0, 0])
    for s, e, st, n in ks:
        per_name[n][0] += 1
        per_name[n][1] += e - s

    window = t1 - t0
    print(f"=== {path}")
    print(f"window {window/1e6:.2f} ms | kernels {len(ks)} | summed {summed/1e6:.2f} ms | "
          f"busy {busy/1e6:.2f} ms | overlap {(summed-busy)/1e6:.3f} ms "
          f"({(summed-busy)/summed*100:.2f}% of kernel time) | idle {(1-busy/window)*100:.1f}%")
    print(f"streams used: {sorted({k[2] for k in ks})}")
    print("kernels by name (count, total ms, mean us):")
    for n, (c, t) in sorted(per_name.items(), key=lambda x: -x[1][1]):
        print(f"   {n:42s} {c:6d} {t/1e6:9.2f} {t/c/1e3:9.1f}")
    print("top cross-stream overlapping pairs (count, overlap ms):")
    for key, c in pairs.most_common(10):
        print(f"   {key[0]:>34s} || {key[1]:<34s} {c:6d} {pair_time[key]/1e6:8.3f}")

    try:
        api = db.execute(
            "SELECT nameId, COUNT(*), SUM(end-start) FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "WHERE start >= ? GROUP BY nameId ORDER BY 3 DESC LIMIT 8", (t0,)).fetchall()
        print("CUDA runtime API in window (count, total ms):")
        for nid, c, t in api:
            print(f"   {strings.get(nid, '?')[:42]:42s} {c:6d} {t/1e6:9.2f}")
    except sqlite3.OperationalError:
        pass
    print()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
