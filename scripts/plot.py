#!/usr/bin/env python3
"""Regenerate the paper's figures (Khan 2026, Computation 14:110) from our measurements.

Run from repro/:  python3 scripts/plot.py
Inputs : results/raw/{sweep_gpu_35337.csv, p3_cpu5.csv, p3_fig4_speedup.csv, p3_threads.csv,
         p3_table8.csv, p2_35348/{nopf.csv,seqbuild.csv}, p2_35348/nsys/*.sqlite}
Outputs: results/plots/fig{3,4,5,6_7,8,9}_*.png and results/summary_tables.md
Palette: validated reference categorical slots (dataviz skill), fixed order, light mode.
"""
import csv
import sqlite3
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RAW = Path("results/raw")
OUT = Path("results/plots")
OUT.mkdir(parents=True, exist_ok=True)

# Validated categorical order (blue, orange, aqua, yellow, magenta) + chart chrome.
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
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

NS = [1, 2, 4, 8, 16, 32, 64]
PAPER_T7 = {  # N(M): (iter, cpu_s, gpu_nostreams_s, gpu_streams_s)
    1: (172, 4.960, 0.202, 0.168), 2: (197, 11.585, 0.404, 0.357), 4: (223, 26.459, 0.841, 0.774),
    8: (291, 68.235, 2.094, 1.974), 16: (325, 152.892, 4.543, 4.361)}


def note(fig, text):
    fig.text(0.01, 0.01, text, fontsize=7, color=MUTED, ha="left", va="bottom")


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def mean_by(rows, key, val):
    d = defaultdict(list)
    for r in rows:
        d[key(r)].append(val(r))
    return {k: st.mean(v) for k, v in d.items()}


def millions(r):
    return int(r["N"]) // 1_000_000


# ---------------------------------------------------------------- data
gpu = list(csv.DictReader(open(RAW / "sweep_gpu_35337.csv")))
g_nostr = mean_by([r for r in gpu if r["variant"] == "gpu_nostreams_s10"], millions, lambda r: float(r["ms"]) / 1e3)
g_str = mean_by([r for r in gpu if r["variant"] == "gpu_streams_s10"], millions, lambda r: float(r["ms"]) / 1e3)
g_iter = {millions(r): int(r["iter"]) for r in gpu}

cpu = list(csv.DictReader(open(RAW / "p3_cpu5.csv")))
c_seq = mean_by(cpu, millions, lambda r: float(r["seq_ms"]) / 1e3)
c_omp16 = mean_by(cpu, millions, lambda r: float(r["omp_ms"]) / 1e3)
c_iter = {millions(r): int(r["seq_iter"]) for r in cpu}


def p2(name):
    rows = []
    for line in open(RAW / "p2_35348" / name):
        if line[0].isdigit():
            rows.append(line.strip().split(","))
    return rows


nopf = defaultdict(list)
for r in p2("nopf.csv"):
    nopf[(int(r[0]) // 1_000_000, r[1])].append(float(r[5]) / 1e3)
seqb = defaultdict(list)
for r in p2("seqbuild.csv"):
    seqb[(int(r[0]) // 1_000_000, r[1])].append(float(r[9]) / 1e3)

t8 = [r for r in csv.DictReader(open(RAW / "p3_table8.csv")) if r["variant"] == "gpu_nostreams_seq_s10"]
spmv_speedup = {int(r["N_M"]): float(r["cpu_spmv"]) / float(r["spmv"]) for r in t8}

thr = defaultdict(list)
for r in csv.DictReader(open(RAW / "p3_threads.csv")):
    thr[(int(r["threads"]), millions(r))].append(float(r["omp_ms"]) / 1e3)
for r in cpu:
    thr[(16, millions(r))].append(float(r["omp_ms"]) / 1e3)
THREADS = [1, 2, 4, 8, 10, 16, 20, 32]
sp = {(t, n): st.mean(thr[(1, n)]) / st.mean(thr[(t, n)]) for t in THREADS for n in NS}

xt = range(len(NS))
xlabels = [f"{n}M" for n in NS]

# ---------------------------------------------------------------- Fig 3: CPU time + iterations (two panels, no dual axis)
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
a.plot(xt, [c_seq[n] for n in NS], color=S1, marker="o", markeredgecolor=SURFACE, markeredgewidth=1.5,
       label="Ours (i9-10900X, mean of 5)")
a.scatter([i for i, n in enumerate(NS) if n in PAPER_T7], [PAPER_T7[n][1] for n in NS if n in PAPER_T7],
          color=S2, zorder=3, s=70, marker="D", facecolor="none", linewidth=1.5, label="Paper, Table 7")
for i, n in enumerate(NS):
    a.text(i + 0.12, c_seq[n] / 1.35, f"{c_seq[n]:.0f} s", ha="left", va="top", fontsize=7, color=INK2)
a.set_yscale("log")
a.set_xticks(xt, xlabels); a.set_xlabel("Unknowns N"); a.set_ylabel("Seconds (log)")
a.set_title("Sequential CPU time"); a.legend(loc="upper left")
b.bar(xt, [c_iter[n] for n in NS], width=0.6, color=S1)
for i, n in enumerate(NS):
    b.text(i, c_iter[n], str(c_iter[n]), ha="center", va="bottom", fontsize=7, color=INK2)
b.set_xticks(xt, xlabels); b.set_xlabel("Unknowns N"); b.set_ylabel("Iterations")
b.set_title("Iterations to convergence (peak at 16M)")
note(fig, "Fig 3 reproduction. Seed 10; iterations identical for sequential, OpenMP and GPU solvers.")
fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "fig3_cpu_time_iterations.png")

# ---------------------------------------------------------------- Fig 4: OpenMP speedup vs threads
fig, ax = plt.subplots(figsize=(6, 3.6))
xs = range(len(THREADS))
lo = [min(sp[(t, n)] for n in NS) for t in THREADS]
hi = [max(sp[(t, n)] for n in NS) for t in THREADS]
md = [st.mean(sp[(t, n)] for n in NS) for t in THREADS]
ax.fill_between(xs, lo, hi, color=S1, alpha=0.18, linewidth=0, label="Range over N = 1M–64M")
ax.plot(xs, md, color=S1, marker="o", markeredgecolor=SURFACE, markeredgewidth=1.5, label="Mean over N")
ax.plot(xs, [min(t, 10) for t in THREADS], color=MUTED, linestyle=(0, (3, 3)), linewidth=1,
        label="Ideal: linear, capped at 10 physical cores")
for i, (t, m) in enumerate(zip(THREADS, md)):
    ax.text(i, m + 0.25, f"{m:.1f}×", ha="center", fontsize=7, color=INK2)
ax.set_xticks(xs, [str(t) for t in THREADS]); ax.set_xlabel("OpenMP threads")
ax.set_ylabel("Speedup vs 1 thread"); ax.set_ylim(0, 11)
ax.set_title("OpenMP speedup plateaus near 6× and drops at 32 threads")
ax.legend(loc="upper left")
note(fig, "Fig 4 reproduction. i9-10900X (10C/20T); 5 runs per point; 32 threads oversubscribe the 20 hardware threads.")
fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "fig4_openmp_speedup.png")

# ---------------------------------------------------------------- Fig 5: GPU speedup over sequential CPU
fig, ax = plt.subplots(figsize=(6, 3.6))
bic = [c_seq[n] / g_str[n] for n in NS]
spm = [spmv_speedup[n] for n in NS]
ax.plot(xt, spm, color=S1, marker="o", markeredgecolor=SURFACE, markeredgewidth=1.5)
ax.plot(xt, bic, color=S2, marker="o", markeredgecolor=SURFACE, markeredgewidth=1.5)
ax.text(len(NS) - 1 + 0.12, bic[-1] + 1.0, f"BiCGStab {bic[-1]:.1f}×", color=INK2, fontsize=8, va="center")
ax.text(len(NS) - 1 + 0.12, spm[-1] - 1.0, f"SpMV {spm[-1]:.1f}×", color=INK2, fontsize=8, va="center")
ax.text(0, spm[0] + 0.8, f"{spm[0]:.1f}×", ha="center", fontsize=7, color=INK2)
ax.text(0, bic[0] - 1.8, f"{bic[0]:.1f}×", ha="center", fontsize=7, color=INK2)
ax.set_xticks(xt, xlabels); ax.set_xlim(-0.3, len(NS) + 0.9); ax.set_ylim(0, 42)
ax.set_xlabel("Unknowns N"); ax.set_ylabel("Speedup vs sequential CPU")
ax.set_title("GPU speedup grows with N toward ≈35×")
ax.legend(["SpMV (CPU vs GPU kernel range)", "BiCGStab (GPU with streams)"], loc="lower right")
note(fig, "Fig 5 reproduction. RTX A4500 vs i9-10900X single thread. SpMV from NVTX ranges in one process.")
fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "fig5_gpu_speedup.png")

# ---------------------------------------------------------------- Fig 8: streams gain, paper vs ours, and the explanation
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
pn = [n for n in NS if n in PAPER_T7]
w = 0.38
paper_gain = [(1 - PAPER_T7[n][3] / PAPER_T7[n][2]) * 100 for n in pn]
our_gain = [(1 - g_str[n] / g_nostr[n]) * 100 for n in pn]
xp = range(len(pn))
a.bar([i - w / 2 - 0.01 for i in xp], paper_gain, width=w, color=S2, label="Paper (Table 7)")
a.bar([i + w / 2 + 0.01 for i in xp], our_gain, width=w, color=S1, label="Ours (same hardware)")
for i in xp:
    a.text(i - w / 2, paper_gain[i] + 0.3, f"{paper_gain[i]:.1f}%", ha="center", fontsize=7, color=INK2)
    a.text(i + w / 2, max(our_gain[i], 0) + 0.3, f"{our_gain[i]:+.1f}%", ha="center", fontsize=7, color=INK2)
a.axhline(0, color=AXIS, linewidth=0.8)
a.set_xticks(xp, [f"{n}M" for n in pn]); a.set_xlabel("Unknowns N"); a.set_ylabel("Time saved by streams (%)")
a.set_title("Streams gain does not reproduce"); a.legend(loc="upper right")

series = [
    ("Paper no-streams", [PAPER_T7[n][2] for n in pn], S2, "o"),
    ("Ours: no-prefetch build", [st.mean(nopf[(n, "gpu_nostreams_nopf_s10")]) for n in pn], S3, "s"),
    ("Ours: CPU-solver-enabled build", [st.mean(seqb[(n, "gpu_nostreams_seq_s10")]) for n in pn], S4, "D"),
    ("Paper streams", [PAPER_T7[n][3] for n in pn], S5, "^"),
]
for label, vals, color, mk in series:
    rel = [(v / g_nostr[n] - 1) * 100 for v, n in zip(vals, pn)]
    b.plot(xp, rel, color=color, marker=mk, markeredgecolor=SURFACE, markeredgewidth=1.2, linewidth=1.2, label=label)
b.axhline(0, color=INK2, linewidth=1)
b.text(len(pn) - 1 + 0.1, 0.4, "ours, default build", fontsize=7, color=INK2, ha="right")
b.set_xticks(xp, [f"{n}M" for n in pn]); b.set_xlabel("Unknowns N")
b.set_ylabel("Time vs our default no-streams (%)")
b.set_title("Paper's no-streams = page-migration cost")
b.legend(loc="lower right", fontsize=7)
note(fig, "Fig 8 / Table 7 analysis. Within any one build configuration, streams change GPU time by ≤ ±1% "
          "(nsys: 1.8% of kernel time overlaps at 1M, 0.26% at 16M).")
fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "fig8_streams_gain.png")

# ---------------------------------------------------------------- Fig 9: per-iteration time, OMP-16 vs GPU streams
fig, ax = plt.subplots(figsize=(6, 3.6))
o_it = [c_omp16[n] / c_iter[n] for n in NS]
g_it = [g_str[n] / g_iter[n] for n in NS]
ax.plot(xt, o_it, color=S1, marker="o", markeredgecolor=SURFACE, markeredgewidth=1.5)
ax.plot(xt, g_it, color=S2, marker="o", markeredgecolor=SURFACE, markeredgewidth=1.5)
ax.text(len(NS) - 1 + 0.12, o_it[-1], f"OpenMP 16T\n{o_it[-1]:.3f} s", color=INK2, fontsize=8, va="center")
ax.text(len(NS) - 1 + 0.12, g_it[-1], f"GPU streams\n{g_it[-1]:.3f} s", color=INK2, fontsize=8, va="center")
ax.set_yscale("log"); ax.set_xticks(xt, xlabels); ax.set_xlim(-0.3, len(NS) + 0.4)
ax.set_xlabel("Unknowns N"); ax.set_ylabel("Seconds per iteration (log)")
ax.set_title("GPU is 4–6× faster per iteration than OpenMP-16")
note(fig, "Fig 9 reproduction. Paper: OpenMP > 0.3 s and GPU < 0.06 s per iteration at 64M.")
fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "fig9_per_iteration.png")

# ---------------------------------------------------------------- Figs 6/7: timeline of 3 iterations from the 1M streams trace
db = sqlite3.connect(RAW / "p2_35348" / "nsys" / "gpu_streams_s10_1M.sqlite")
strings = dict(db.execute("SELECT id, value FROM StringIds"))
ks = db.execute("SELECT start, end, streamId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
spmv_starts = [s for s, e, sid, n in ks if strings[n].startswith("mat_vec")]
t0, t1 = spmv_starts[100], spmv_starts[106]   # three iterations mid-solve
win = [(s, e, sid, strings[n]) for s, e, sid, n in ks if t0 - 60_000 <= s < t1]
kcolor = {"mat_vec_hepta_cuda_kernel": S1, "axpy_kernel_val": S2, "copy_kernel": S3,
          "dot_kernel": S4, "reduce_1Block_kernel": S5}
streams = sorted({w[2] for w in win})
lane = {sid: i for i, sid in enumerate(streams)}
fig, ax = plt.subplots(figsize=(10, 2.8))
base = win[0][0]
for s, e, sid, n in win:
    ax.broken_barh([((s - base) / 1e3, (e - s) / 1e3)], (lane[sid] - 0.32, 0.64),
                   facecolor=kcolor.get(n, MUTED), edgecolor=SURFACE, linewidth=0.6)
ax.set_yticks(range(len(streams)), [f"s{i + 1} (id {sid})" for i, sid in enumerate(streams)])
ax.invert_yaxis(); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
ax.set_xlabel("Time (µs)")
ax.set_title("Streams timeline, 1M unknowns, 3 iterations: little overlap between streams")
handles = [Patch(color=c) for c in kcolor.values()]
ax.legend(handles, ["SpMV", "axpy", "copy", "dot", "reduce"], ncol=5, loc="upper center",
          bbox_to_anchor=(0.5, -0.32))
note(fig, "Figs 6/7 analogue from nsys (job 35348). Overlapping pairs seen: axpy@s2‖copy@s4 (T6/T8‖T7), "
          "axpy@s2‖copy@s5 (T16‖T14), axpy@s4‖dot@s3 (T27‖T30).")
fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "fig6_7_streams_timeline.png")

# ---------------------------------------------------------------- Fig 10: prefetch experiment (patch 04)
pf = defaultdict(list)
for r in csv.DictReader(open(RAW / "exp_prefetch" / "timings.csv")):
    pf[(millions(r), r["build"], r["fix"], r["variant"])].append(float(r["ms"]) / 1e3)
pfm = {k: st.mean(v) for k, v in pf.items()}
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
for label, key, color, mk, ls in [("seq, original", ("seq", "orig"), S4, "D", "-"), ("nopf, original", ("nopf", "orig"), S3, "s", "-"),
                                  ("seq, fixed", ("seq", "fix"), S4, "x", "none"), ("nopf, fixed", ("nopf", "fix"), S3, "+", "none")]:
    ns = [n for n in NS if (n, *key, "nostreams") in pfm]
    a.plot([NS.index(n) for n in ns], [(pfm[(n, *key, "nostreams")] / pfm[(n, "def", "fix", "nostreams")] - 1) * 100 for n in ns],
           color=color, marker=mk, linestyle=ls, linewidth=1.4, markersize=7, label=label)
pn5 = [n for n in NS if n in PAPER_T7]
a.plot([NS.index(n) for n in pn5], [(PAPER_T7[n][2] / pfm[(n, "def", "fix", "nostreams")] - 1) * 100 for n in pn5],
       color=S2, marker="o", linewidth=1.4, label="paper no-streams")
a.axhline(0, color=INK2, linewidth=1); a.set_xticks(range(len(NS)), xlabels); a.set_xlabel("Unknowns N")
a.set_ylabel("No-streams time vs fixed default (%)"); a.set_title("Page migration = the paper's slower baseline"); a.legend(fontsize=7)
for label, key, color in [("default, fixed", ("def", "fix"), S1), ("seq, fixed", ("seq", "fix"), S4), ("nopf, fixed", ("nopf", "fix"), S3)]:
    ns = [n for n in NS if (n, *key, "streams") in pfm]
    b.plot([NS.index(n) for n in ns], [(1 - pfm[(n, *key, "streams")] / pfm[(n, *key, "nostreams")]) * 100 for n in ns],
           color=color, marker="o", label=label)
b.plot([NS.index(n) for n in pn5], [(1 - PAPER_T7[n][3] / PAPER_T7[n][2]) * 100 for n in pn5], color=S2, marker="o",
       linestyle="--", label="paper")
b.axhline(0, color=INK2, linewidth=1); b.set_xticks(range(len(NS)), xlabels); b.set_xlabel("Unknowns N")
b.set_ylabel("Time saved by streams (%)"); b.set_title("Without migration, streams gain ≈ 0"); b.legend(fontsize=7)
note(fig, "Prefetch experiment (patch 04). def/nopf: 5 runs; seq: 3 runs. GPU page faults in the timed solve at 1M: "
          "seq-orig 491 pages, nopf-orig 518, all fixed builds 0.")
fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "fig10_prefetch_experiment.png")

# ---------------------------------------------------------------- Fig 11: Phase 5, removing the serialization
def idle_pct(path):
    db = sqlite3.connect(path); nm = dict(db.execute("SELECT id, value FROM StringIds"))
    kk = [(a, b) for a, b, n in db.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")]
    names = [nm[n] for _, _, n in db.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")]
    t0 = next(k[0] for k, n in zip(kk, names) if n.startswith("mat_vec")); kk = [k for k in kk if k[0] >= t0]
    busy, cs, ce = 0, None, None
    for a, b in kk:
        if ce is None or a > ce:
            busy += (ce - cs) if ce else 0; cs, ce = a, b
        else:
            ce = max(ce, b)
    busy += ce - cs
    return 100 * (1 - busy / (max(k[1] for k in kk) - t0))

P5 = RAW / "p5"
p5 = defaultdict(list)
for r in csv.DictReader(open(P5 / "timings.csv")):
    if r["K"] == "1":
        p5[(millions(r), r["mode"])].append(float(r["ms"]) / 1e3)
MODES = [("streams", "paper streams", S2), ("events", "step 1: events", S3), ("async1", "step 2: device scalars, 1 stream", S4),
         ("async", "step 3: device scalars, 3 streams", S1)]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
w = 0.2
for j, (m, label, color) in enumerate(MODES):
    vals = [idle_pct(P5 / "nsys" / f"{m}_{n}M.sqlite") for n in (1, 16)]
    xs = [i + (j - 1.5) * (w + 0.02) for i in range(2)]
    a.bar(xs, vals, width=w, color=color, label=label)
    for x_, v in zip(xs, vals):
        a.text(x_, v + 0.25, f"{v:.1f}", ha="center", fontsize=7, color=INK2)
a.set_xticks(range(2), ["1M", "16M"]); a.set_ylabel("GPU idle in solve window (%)")
a.set_title("Serialization removed: idle 14% → 4% at 1M"); a.legend(fontsize=7)
for m, label, color in MODES:
    vals = [(st.mean(p5[(n, m)]) / st.mean(p5[(n, "nostreams")]) - 1) * 100 for n in NS]
    b.plot(range(len(NS)), vals, color=color, marker="o", label=label)
b.axhline(0, color=INK2, linewidth=1); b.set_xticks(range(len(NS)), xlabels); b.set_xlabel("Unknowns N")
b.set_ylabel("Time vs paper no-streams (%)"); b.set_title("Time saved: ≤5% at 1M, ≈0 at 64M")
note(fig, "Phase 5 (job 35538, jrcai16): bicgstab_async.cu, prefetched data, K=1, 5 runs per point; iteration counts identical in all modes.")
fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "fig11_phase5_serialization.png")

# ---------------------------------------------------------------- Fig 12: Phase 6, fusion + gather SpMV + CUDA Graphs
p6 = defaultdict(list)
for r in csv.DictReader(open(RAW / "p6" / "timings.csv")):
    p6[(millions(r), r["mode"] + ("" if r["K"] == "1" else f" K{r['K']}"))].append(float(r["ms"]) / 1e3)
p6m = {k: st.mean(v) for k, v in p6.items()}


def kernel_groups(path, groups):
    db = sqlite3.connect(path); nm = dict(db.execute("SELECT id, value FROM StringIds"))
    rows = [(a, b, nm[n]) for a, b, n in db.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")]
    t0 = next(a for a, b, n in rows if n.startswith(groups[0][1][0]))
    out = {g: 0.0 for g, _ in groups}
    for a, b, n in rows:
        if a < t0:
            continue
        for g, prefixes in groups:
            if any(n.startswith(px) for px in prefixes):
                out[g] += (b - a) / 1e9
                break
    return out


fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.7))
for m, label, color in [("async", "Phase 5: async (no syncs)", S3), ("fused", "Phase 6: fused + gather SpMV", S1),
                        ("graph K10", "Phase 6: fused + CUDA Graph (K=10)", S2)]:
    v = [p6m[(n, "nostreams")] / p6m[(n, m)] for n in NS]
    a.plot(range(len(NS)), v, color=color, marker="o", label=label)
    if m == "fused":
        for i in (0, len(NS) - 1):
            a.text(i + (-0.1 if i == 0 else -0.15), v[i] - (0.17 if i == 0 else 0.06), f"fused {v[i]:.2f}×",
                   ha="left" if i == 0 else "right", fontsize=8, color=INK2)
a.axhline(1, color=INK2, linewidth=1); a.set_ylim(0.9, 1.85)
a.set_xticks(range(len(NS)), xlabels); a.set_xlabel("Unknowns N"); a.set_ylabel("Speedup vs paper's GPU solver")
a.set_title("Fusion: 1.43–1.71× faster, same iterations"); a.legend(fontsize=7, loc="upper right")
paper_k = kernel_groups(RAW / "p2_35348" / "nsys" / "gpu_nostreams_s10_16M.sqlite",
                        [("SpMV", ["mat_vec"]), ("vector ops", ["axpy", "copy"]), ("reductions", ["dot", "reduce"])])
fused_k = kernel_groups(RAW / "p6" / "nsys" / "fused_K1_16M.sqlite",
                        [("SpMV", ["f2_", "f4_"]), ("vector ops", ["f1_", "f3_", "f5_"]), ("reductions", ["r2_", "r4_", "r5_"])])
left = [0.0, 0.0]
for g, color in [("SpMV", S1), ("vector ops", S2), ("reductions", S4)]:
    vals = [paper_k[g], fused_k[g]]
    b.barh([1, 0], vals, left=left, color=color, height=0.5, edgecolor=SURFACE, linewidth=2, label=g)
    for y, v_, l_ in zip([1, 0], vals, left):
        if v_ > 0.25:
            b.text(l_ + v_ / 2, y, f"{v_:.2f}", ha="center", va="center", fontsize=8, color="white")
    left = [l + v for l, v in zip(left, vals)]
b.set_yticks([1, 0], ["paper (cuBLAS + atomic SpMV)", "fused (8 kernels/iter)"]); b.grid(axis="y", visible=False); b.grid(axis="x")
b.set_xlabel("Kernel time at 16M (s)"); b.set_title("Savings come from the vector operations")
b.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
note(fig, "Phase 6 (job 35546, jrcai16): 5 runs per point; iteration counts and ||x|| identical to the paper's code at every N. "
          "Right: nsys kernel time at 16M; fused SpMV includes its fused dot products.")
fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "fig12_phase6_fusion.png")

# ---------------------------------------------------------------- summary tables (table view for every figure)
L = ["# Summary tables (generated by scripts/plot.py)\n",
     "## Table 7 / Figs 3, 5, 8, 9 (seconds; GPU mean of 5, CPU mean of 5)\n",
     "| N | Iter (paper / ours) | CPU seq (paper / ours) | GPU no-str (paper / ours) | GPU str (paper / ours) "
     "| Streams gain (paper / ours) | GPU vs seq | SpMV speedup | OMP-16 s/iter | GPU s/iter |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for n in NS:
    p = PAPER_T7.get(n)
    pi, pc, pg, ps = (str(p[0]), f"{p[1]:.3f}", f"{p[2]:.3f}", f"{p[3]:.3f}") if p else ("—",) * 4
    pgain = f"{(1 - p[3] / p[2]) * 100:.1f}%" if p else "—"
    L.append(f"| {n}M | {pi} / {g_iter[n]} | {pc} / {c_seq[n]:.3f} | {pg} / {g_nostr[n]:.3f} | {ps} / {g_str[n]:.3f} "
             f"| {pgain} / {(1 - g_str[n] / g_nostr[n]) * 100:+.1f}% | {c_seq[n] / g_str[n]:.1f}× "
             f"| {spmv_speedup[n]:.1f}× | {c_omp16[n] / c_iter[n]:.4f} | {g_str[n] / g_iter[n]:.4f} |")
L += ["\n## Fig 4: OpenMP speedup vs 1 thread (5 runs per cell)\n",
      "| Threads | " + " | ".join(xlabels) + " |", "|---" * (len(NS) + 1) + "|"]
for t in THREADS:
    L.append(f"| {t} | " + " | ".join(f"{sp[(t, n)]:.2f}×" for n in NS) + " |")
Path("results/summary_tables.md").write_text("\n".join(L) + "\n")
print("wrote results/summary_tables.md")
