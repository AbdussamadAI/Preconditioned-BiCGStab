#!/usr/bin/env python3
"""Phase 7 figures and tables: CUDA Graph execution modes and multi-GPU BiCGStab on the paper's system
(seed-10 hepta-diagonal matrix, N = 1-64 million, the paper's stopping rule).

Run from repro/:  python3 scripts/plot_p7.py
Inputs : results/raw/p7/{e1_1gpu,e2_2gpu,e3_k,e4_split}.csv, results/raw/p7/nsys/*.sqlite
Outputs: results/plots/fig13..fig18_*.png and results/p7_tables.md
Statistic: median over repetitions (the warm-up solve is never recorded). Per-iteration times divide by the
number of iterations executed (the paper's count + 1, since the paper counts from 0).
Palette: same validated categorical order and chrome as scripts/plot.py; each execution mode keeps its colour.
"""
import csv
import sqlite3
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAW = Path("results/raw/p7")
OUT = Path("results/plots")
OUT.mkdir(parents=True, exist_ok=True)

S1, S2, S3, S4, S5, S6, S7 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK2,
    "lines.linewidth": 2, "lines.markersize": 6, "font.family": "DejaVu Sans",
})

MODES = ["host:1", "stream:1", "stream:10", "graph:1", "graph:10", "while:1", "while:10"]
STYLE = {
    "host:1":    (S2, "host sync after each reduction"),
    "stream:1":  (S1, "stream, convergence check every iteration"),
    "stream:10": (S5, "stream, check every 10 iterations"),
    "graph:1":   (S4, "graph, 1 iteration per launch"),
    "graph:10":  (S3, "graph, 10 iterations per launch"),
    "while:1":   (S7, "whole solve in one graph (WHILE)"),
    "while:10":  (S6, "one graph (WHILE), 10 iterations per pass"),
}
SHORT = {"host:1": "host", "stream:1": "stream:1", "stream:10": "stream:10", "graph:1": "graph:1",
         "graph:10": "graph:10", "while:1": "while:1", "while:10": "while:10"}
NS = [1, 2, 4, 8, 16, 32, 64]
PAPER_ITERS = {1: 172, 2: 197, 4: 223, 8: 291, 16: 325, 32: 294, 64: 318}
MK = dict(marker="o", markeredgecolor=SURFACE, markeredgewidth=1.2, markersize=6)


def load(name):
    p = RAW / name
    if not p.exists():
        return []
    with open(p) as f:
        return [r for r in csv.DictReader(f) if r["tag"] != "tag"]


def ok(r):
    return r["status"] == "ok"


def med(rows, key, val="us_per_iter"):
    d = defaultdict(list)
    for r in rows:
        if ok(r):
            d[key(r)].append(float(r[val]))
    return {k: st.median(v) for k, v in d.items()}


def mk(r):
    return f'{r["mode"]}:{r["K"]}'


def M(r):
    return int(r["N"]) // 1000000


def note(fig, text):
    fig.text(0.01, -0.02, text, fontsize=7, color=MUTED, ha="left", va="top")


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def xcat(ax, ns=NS):
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([f"{n}M" for n in ns])
    ax.set_xlabel("unknowns N")


tables = []
e1, e2 = load("e1_1gpu.csv"), load("e2_2gpu.csv")
allr = e1 + e2
t = med(allr, lambda r: (M(r), int(r["gpus"]), r["comm"], mk(r)))
tt = med(allr, lambda r: (M(r), int(r["gpus"]), r["comm"], mk(r)), "time_ms")
bld = med(allr, lambda r: (M(r), int(r["gpus"]), r["comm"], mk(r)), "build_ms")

# ------------------------------------------------------------------ correctness: iterations and ||x||
if allr:
    agree = defaultdict(set)
    for r in allr:
        if ok(r):
            agree[(M(r), r["gpus"], r["comm"])].add((r["iters"], r["xnorm"]))
    rows = ["| N | paper's iterations | 1 GPU, all modes | 2 GPUs P2P, all modes | 2 GPUs NCCL, all modes | ‖x‖ (1 GPU) | ‖x‖ (2 GPUs) |",
            "|---|---|---|---|---|---|---|"]
    for n in NS:
        a = agree.get((n, "1", "none"), set()); b = agree.get((n, "2", "p2p"), set()); c = agree.get((n, "2", "nccl"), set())
        f = lambda s: ", ".join(sorted({i for i, _ in s})) + ("" if len(s) == 1 else f" ({len(s)} distinct results!)")  # noqa: E731
        rows.append(f"| {n}M | {PAPER_ITERS[n]} | {f(a)} | {f(b)} | {f(c)} | {next(iter(a))[1] if a else '–'} | "
                    f"{', '.join(sorted({x for _, x in b | c}))} |")
    tables.append(("Correctness: iteration counts and ‖x‖ in every mode (paper's Table 7 / Fig. 3 iterations)", rows))

# ------------------------------------------------------------------ fig13: graph modes on 1 GPU
if e1:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = range(len(NS))
    bw = 0.26
    rng = defaultdict(list)                  # run-to-run variation: median over modes of (max - min) across repetitions
    reps = defaultdict(list)
    for r in e1:
        if ok(r):
            reps[(M(r), mk(r))].append(float(r["us_per_iter"]))
    for (n_, m_), v in reps.items():
        rng[n_].append(max(v) - min(v))
    for i, n_ in enumerate(NS):
        h = st.median(rng[n_]) / 2
        a.fill_between([i - 0.45, i + 0.45], -h, h, color=GRID, linewidth=0, zorder=0,
                       label="run-to-run variation" if i == 0 else None)
    for j, m in enumerate(["host:1", "graph:10", "while:1"]):
        c, lab = STYLE[m]
        ys = [t[(n, 1, "none", "stream:1")] - t[(n, 1, "none", m)] for n in NS]
        a.bar([i + (j - 1) * (bw + 0.02) for i in x], ys, width=bw, color=c, label=lab)
    a.axhline(0, color=MUTED, linewidth=1)
    xcat(a); a.set_ylabel("time saved per iteration vs stream:1 (µs)")
    a.set_title("A. Time saved per iteration, 1 GPU")
    a.legend(loc="upper center", fontsize=7)
    for m in ["host:1", "stream:10", "graph:1", "graph:10", "while:1", "while:10"]:
        c, lab = STYLE[m]
        b.plot(x, [100 * (t[(n, 1, "none", "stream:1")] / t[(n, 1, "none", m)] - 1) for n in NS], color=c, label=lab, **MK)
    b.axhline(0, color=MUTED, linewidth=1)
    xcat(b); b.set_ylabel("gain over stream, check every iteration (%)")
    b.set_title("B. Gain from fewer launches and host syncs")
    b.legend(loc="lower right", fontsize=7)
    note(fig, "Paper's matrix (seed 10) and stopping rule; RTX A4500, CUDA 12.4.1. Median of 5 (3 at 64M). "
              "All modes give identical iterations and ‖x‖.\n"
              "Grey band in A: half the spread between repeated runs; differences inside it are not significant.")
    save(fig, "fig13_graph_modes_1gpu.png")
    rows = ["| N | iters | " + " | ".join(SHORT[m] for m in MODES) + " | graph build: graph:10 / while:1 (ms) |",
            "|---|---|" + "---|" * len(MODES) + "---|"]
    for n in NS:
        base = t[(n, 1, "none", "stream:1")]
        cells = [f"{t[(n, 1, 'none', m)]:.0f} ({100 * (base / t[(n, 1, 'none', m)] - 1):+.1f}%)" if (n, 1, "none", m) in t else "–"
                 for m in MODES]
        rows.append(f"| {n}M | {PAPER_ITERS[n]} | " + " | ".join(cells)
                    + f" | {bld.get((n, 1, 'none', 'graph:10'), 0):.2f} / {bld.get((n, 1, 'none', 'while:1'), 0):.2f} |")
    tables.append(("E1. 1 GPU: time per iteration (µs) and gain over stream:1", rows))
    rows = ["| N | stream:1 solve (ms) | while:1 solve (ms) | saved (ms) | saved per iteration (µs) |", "|---|---|---|---|---|"]
    for n in NS:
        s_, w_ = tt[(n, 1, "none", "stream:1")], tt[(n, 1, "none", "while:1")]
        rows.append(f"| {n}M | {s_:.1f} | {w_:.1f} | {s_ - w_:.2f} | {1000 * (s_ - w_) / (PAPER_ITERS[n] + 1):.1f} |")
    tables.append(("E1b. 1 GPU: whole solve, stream:1 vs one WHILE graph", rows))

# ------------------------------------------------------------------ fig14: iterations per graph launch (K), 1M
e3 = load("e3_k.csv")
if e3:
    tk = med(e3, lambda r: (int(r["gpus"]), r["mode"], int(r["K"])))
    Ks = sorted({k[2] for k in tk})
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for a, g in zip(axs, [1, 2]):
        for mode, c, lab in [("stream", S1, "stream: host check every K iterations"),
                             ("graph", S3, "graph: K iterations per launch"),
                             ("while", S7, "one WHILE graph: K iterations per pass")]:
            a.plot(range(len(Ks)), [tk[(g, mode, K)] for K in Ks], color=c, label=lab, **MK)
        a.set_xticks(range(len(Ks))); a.set_xticklabels([str(K) for K in Ks]); a.set_xlabel("K")
        a.set_ylabel("time per iteration (µs)")
        a.set_title(f"{'AB'[g - 1]}. N = 1M, {g} GPU{'s' if g > 1 else ''}")
    axs[0].legend(loc="upper right", fontsize=7)
    note(fig, "Median of 7 solves. Iterations launched after convergence inside a batch do nothing.")
    save(fig, "fig14_iterations_per_launch.png")
    rows = ["| GPUs | mode | " + " | ".join(f"K={K}" for K in Ks) + " |", "|---|---|" + "---|" * len(Ks)]
    for g in [1, 2]:
        for mode in ["stream", "graph", "while"]:
            rows.append(f"| {g} | {mode} | " + " | ".join(f"{tk[(g, mode, K)]:.1f}" for K in Ks) + " |")
    tables.append(("E3. N = 1M: time per iteration (µs) vs iterations per launch K", rows))

# ------------------------------------------------------------------ fig15: 1 -> 2 GPUs
if e2:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = range(len(NS))
    for m in ["host:1", "stream:1", "graph:10", "while:1"]:
        c, lab = STYLE[m]
        a.plot(x, [t[(n, 1, "none", m)] / t[(n, 2, "p2p", m)] for n in NS], color=c, label=lab + " — P2P", **MK)
    for m in ["stream:1", "graph:10"]:
        c, lab = STYLE[m]
        a.plot(x, [t[(n, 1, "none", m)] / t[(n, 2, "nccl", m)] for n in NS], color=c, linestyle=(0, (4, 2)),
               label=lab + " — NCCL", **MK)
    a.axhline(2.0, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    a.text(0, 1.99, "ideal 2×", fontsize=7, color=MUTED, ha="left", va="top")
    xcat(a); a.set_ylabel("2-GPU speedup per iteration (same mode)")
    a.set_title("A. Two GPUs vs one, by execution mode")
    a.legend(loc="lower right", fontsize=7)
    base = {n: tt[(n, 1, "none", "stream:1")] for n in NS}
    for lab, g, cm, m, c, ls in [("1 GPU, one WHILE graph", 1, "none", "while:1", S7, "-"),
                                 ("2 GPUs NCCL, stream", 2, "nccl", "stream:1", S1, (0, (4, 2))),
                                 ("2 GPUs NCCL, graph:10", 2, "nccl", "graph:10", S3, (0, (4, 2))),
                                 ("2 GPUs P2P, stream", 2, "p2p", "stream:1", S1, "-"),
                                 ("2 GPUs P2P, one WHILE graph", 2, "p2p", "while:1", S6, "-")]:
        b.plot(x, [base[n] / tt[(n, g, cm, m)] for n in NS], color=c, linestyle=ls, label=lab, **MK)
    b.axhline(1.0, color=MUTED, linewidth=1)
    xcat(b); b.set_ylabel("speedup over 1 GPU, stream:1 (whole solve)")
    b.set_title("B. Graphs and two GPUs combined")
    b.legend(loc="center right", fontsize=7)
    note(fig, "2× RTX A4500 connected by NVLink. Identical iterations on 1 and 2 GPUs. NCCL cannot be placed inside a "
              "WHILE graph (CUDA 12.4 / NCCL 2.21), so its best graph mode is graph:10.")
    save(fig, "fig15_two_gpus.png")
    rows = ["| N | mode | 1 GPU (µs/it) | 2 GPUs P2P (µs/it) | speedup | 2 GPUs NCCL (µs/it) | speedup |", "|---|---|---|---|---|---|---|"]
    for n in NS:
        for m in MODES:
            o = t[(n, 1, "none", m)]; p = t.get((n, 2, "p2p", m)); q = t.get((n, 2, "nccl", m))
            rows.append(f"| {n}M | {SHORT[m]} | {o:.0f} | " + (f"{p:.0f} | {o / p:.2f}×" if p else "– | –") + " | "
                        + (f"{q:.0f} | {o / q:.2f}×" if q else "not possible | –") + " |")
    tables.append(("E2. 1 GPU vs 2 GPUs, time per iteration", rows))
    rows = ["| N | 1 GPU stream:1 (ms) | best 1 GPU | best 2 GPUs NCCL | best 2 GPUs P2P | overall speedup |", "|---|---|---|---|---|---|"]
    for n in NS:
        def best(g, cm):
            return min((v, k[3]) for k, v in tt.items() if k[0] == n and k[1] == g and k[2] == cm)
        b1, bn, bp = best(1, "none"), best(2, "nccl"), best(2, "p2p")
        rows.append(f"| {n}M | {base[n]:.1f} | {b1[0]:.1f} ({SHORT[b1[1]]}) | {bn[0]:.1f} ({SHORT[bn[1]]}) | "
                    f"{bp[0]:.1f} ({SHORT[bp[1]]}) | {base[n] / min(b1[0], bn[0], bp[0]):.2f}× |")
    tables.append(("E2b. Whole solve (ms): 1 GPU stream:1 vs the best configuration", rows))
    # two GPUs on twice the problem, from the same data (per-iteration times)
    fig, a = plt.subplots(figsize=(7, 3.8))
    pairs = [(n, 2 * n) for n in NS if 2 * n in NS]
    rows = ["| N per GPU | mode | 1 GPU, N (µs/it) | 2 GPUs, 2N (µs/it) | efficiency |", "|---|---|---|---|---|"]
    for m, cm, ls in [("stream:1", "p2p", "-"), ("while:1", "p2p", "-"), ("stream:1", "nccl", (0, (4, 2)))]:
        c, lab = STYLE[m]
        ys = [t[(n, 1, "none", m)] / t[(n2, 2, cm, m)] for n, n2 in pairs]
        a.plot(range(len(pairs)), ys, color=c, linestyle=ls, label=f"{lab} — {cm.upper()}", **MK)
        for (n, n2), y in zip(pairs, ys):
            rows.append(f"| {n}M | {SHORT[m]} {cm.upper()} | {t[(n, 1, 'none', m)]:.0f} | {t[(n2, 2, cm, m)]:.0f} | {y:.2f} |")
    a.axhline(1.0, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    a.set_xticks(range(len(pairs))); a.set_xticklabels([f"{n}M → {n2}M" for n, n2 in pairs])
    a.set_xlabel("1 GPU with N unknowns → 2 GPUs with 2N unknowns")
    a.set_ylabel("efficiency (per-iteration time ratio)")
    a.set_title("Two GPUs solving a problem twice as large")
    a.legend(loc="lower right", fontsize=7)
    note(fig, "Same runs as Fig. 15; per-iteration times, so the different iteration counts do not matter.")
    save(fig, "fig17_twice_the_problem.png")
    tables.append(("E2c. Two GPUs on twice the problem (per-iteration efficiency)", rows))

# ------------------------------------------------------------------ fig16: 2-GPU time split
e4 = load("e4_split.csv")
if e4:
    ts = med(e4, lambda r: (M(r), int(r["gpus"]), r["halo"], r["ar"], mk(r)))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    rows = ["| N | mode | 1 GPU | 2 GPUs, no communication | + halo exchange | + all-reduce | 2 GPUs total | halo share | all-reduce share |",
            "|---|---|---|---|---|---|---|---|---|"]
    for a, m, tag in zip(axs, ["stream:1", "while:1"], "AB"):
        x = range(len(NS))
        comp = [ts[(n, 2, "0", "0", m)] for n in NS]
        halo = [max(ts[(n, 2, "1", "0", m)] - ts[(n, 2, "0", "0", m)], 0) for n in NS]
        full = [ts[(n, 2, "1", "1", m)] for n in NS]
        arr = [max(f - c - h, 0) for f, c, h in zip(full, comp, halo)]
        one = [ts[(n, 1, "1", "1", m)] for n in NS]
        rc = [c / o for c, o in zip(comp, one)]; rh = [h / o for h, o in zip(halo, one)]; ra = [r_ / o for r_, o in zip(arr, one)]
        a.bar(x, rc, width=0.62, color=S1, label="computation (2 GPUs, no communication)")
        a.bar(x, rh, width=0.62, bottom=rc, color=S3, label="halo exchange (2 per iteration)", edgecolor=SURFACE, linewidth=1)
        a.bar(x, ra, width=0.62, bottom=[p + q for p, q in zip(rc, rh)], color=S2, label="all-reduce (3 per iteration)",
              edgecolor=SURFACE, linewidth=1)
        a.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (1, 2)))
        for i, f in enumerate(full):
            a.text(i, f / one[i] + 0.01, f"{one[i] / f:.2f}×", ha="center", fontsize=7, color=INK2)
        xcat(a); a.set_ylabel("2-GPU time per iteration / 1-GPU time"); a.set_ylim(0, 0.8)
        a.set_title(f"{tag}. {STYLE[m][1]}")
        for i, n in enumerate(NS):
            rows.append(f"| {n}M | {SHORT[m]} | {one[i]:.0f} | {comp[i]:.0f} | {halo[i]:.1f} | {arr[i]:.1f} | {full[i]:.0f} | "
                        f"{100 * halo[i] / full[i]:.1f}% | {100 * arr[i] / full[i]:.1f}% |")
    axs[0].legend(loc="upper right", fontsize=7)
    note(fig, "2 GPUs, P2P over NVLink, fixed 300 iterations, median of 3. Each kind of communication switched off in turn; "
              "dotted line: ideal (half the 1-GPU time); labels: 2-GPU speedup.")
    save(fig, "fig16_two_gpu_time_split.png")
    tables.append(("E4. Where the 2-GPU time goes (µs per iteration, P2P)", rows))

# ------------------------------------------------------------------ fig18: Nsight Systems at 1M
nsdir = RAW / "nsys"
NS_IT = 100
ns = {}
for db in sorted(nsdir.glob("n1M_*.sqlite")) if nsdir.exists() else []:
    _, mode, g = db.stem.split("_")
    P = int(g[1:])
    con = sqlite3.connect(db)
    cur = con.cursor()
    rng = sorted(cur.execute("SELECT start, end FROM NVTX_EVENTS WHERE text IS NOT NULL").fetchall())[-P:]
    if not rng:
        continue
    t0, t1 = min(r[0] for r in rng), max(r[1] for r in rng)
    busy = []
    has_k = cur.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_KERNEL'").fetchone()
    for (d,) in (cur.execute("SELECT DISTINCT deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall() if has_k else []):
        ks = cur.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? AND end>? AND start<? ORDER BY start",
                         (d, t0, t1)).fetchall()
        tot, cs, ce = 0, None, None
        for s_, e_ in ks:
            s_, e_ = max(s_, t0), min(e_, t1)
            if cs is None or s_ > ce:
                tot += (ce - cs) if cs is not None else 0
                cs, ce = s_, e_
            else:
                ce = max(ce, e_)
        tot += (ce - cs) if cs is not None else 0
        if len(ks) > 10:
            busy.append(tot)
    api = defaultdict(lambda: [0, 0.0])
    for nm, n_, ts_ in cur.execute(
            "SELECT s.value, COUNT(*), SUM(MIN(r.end,?) - MAX(r.start,?)) FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
            "JOIN StringIds s ON s.id = r.nameId WHERE r.end>? AND r.start<? GROUP BY s.value", (t1, t0, t0, t1)):
        key = "sync" if "Synchronize" in nm else ("launch" if ("Launch" in nm or "nccl" in nm.lower()) else "other")
        api[key][0] += n_; api[key][1] += ts_
    con.close()
    ns[(mode, P)] = dict(span=(t1 - t0) / 1e3, busy=[b_ / 1e3 for b_ in busy], api=api)
for P in (1, 2):   # nsys 2023.1 cannot decode WHILE graphs: span measured, kernel time from graph:10, counts from the program
    w, ref = ns.get(("whileK1", P)), ns.get(("graphK10", P))
    if w and ref and not w["busy"]:
        w["busy"] = ref["busy"]; w["inferred"] = True
        w["api"]["launch"] = [3 * P, float("nan")]; w["api"]["sync"] = [1 * P, float("nan")]
if ns:
    order = ["host", "streamK1", "graphK1", "graphK10", "whileK1"]
    labs = {"host": "host sync", "streamK1": "stream:1", "graphK1": "graph:1", "graphK10": "graph:10", "whileK1": "while:1"}
    rows = ["| mode | GPUs | time per iteration (µs) | GPU busy | launch calls per iteration | CPU µs in launch calls per iteration | host syncs per iteration |",
            "|---|---|---|---|---|---|---|"]
    for P in (1, 2):
        for o in order:
            d = ns.get((o, P))
            if not d:
                continue
            bz = ", ".join(f"{100 * b_ / d['span']:.0f}%" for b_ in d["busy"]) + (" (inferred)" if d.get("inferred") else "")
            la, sy = d["api"]["launch"], d["api"]["sync"]
            rows.append(f"| {labs[o]} | {P} | {d['span'] / NS_IT:.0f} | {bz} | {la[0] / P / NS_IT:.2f} | "
                        + (f"{la[1] / 1e3 / P / NS_IT:.1f}" if la[1] == la[1] else "n/a") + f" | {sy[0] / P / NS_IT:.2f} |")
    tables.append(("E5. Nsight Systems, N = 1M, 100 iterations (per GPU)", rows))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
    w = 0.38
    for j, (P, c) in enumerate([(1, S1), (2, S3)]):
        xs = [i + (j - 0.5) * (w + 0.02) for i in range(len(order))]
        ys = [100 * ns[(o, P)]["busy"][0] / ns[(o, P)]["span"] for o in order]
        a.bar(xs, ys, width=w, color=c, label="1 GPU" if P == 1 else "2 GPUs (GPU 0)")
        for i, (x_, y_) in enumerate(zip(xs, ys)):
            a.text(x_, y_ + 1.5, f"{y_:.0f}%" + ("*" if ns[(order[i], P)].get("inferred") else ""), ha="center", fontsize=7, color=INK2)
        ys2 = [ns[(o, P)]["api"]["launch"][0] / P / NS_IT for o in order]
        b.bar(xs, ys2, width=w, color=c, label="1 GPU" if P == 1 else "2 GPUs (per GPU)")
        for x_, y_ in zip(xs, ys2):
            b.text(x_, y_ + 0.15, f"{y_:.2g}", ha="center", fontsize=7, color=INK2)
    for ax_ in (a, b):
        ax_.set_xticks(range(len(order))); ax_.set_xticklabels([labs[o] for o in order])
    a.set_ylabel("GPU busy (% of solve time)"); a.set_ylim(0, 125)
    a.set_title("A. Share of the solve the GPU is computing")
    a.legend(loc="upper left", ncol=2)
    b.set_ylabel("host launch calls per iteration"); b.set_ylim(0, 11)
    b.set_title("B. CPU calls needed per iteration")
    note(fig, "Nsight Systems, N = 1M, 100 iterations. *while:1: solve time measured; kernel time taken from graph:10 "
              "(the installed Nsight 2023.1 cannot read WHILE graphs).")
    save(fig, "fig18_nsight.png")

with open("results/p7_tables.md", "w") as f:
    f.write("# Phase 7 tables — CUDA Graphs and two GPUs on the paper's system\n\nGenerated by `scripts/plot_p7.py` from "
            "`results/raw/p7/`. Medians over repetitions; per-iteration times divide by the iterations executed.\n\n")
    for title, rows in tables:
        f.write(f"## {title}\n\n" + "\n".join(rows) + "\n\n")
print("wrote results/p7_tables.md")
