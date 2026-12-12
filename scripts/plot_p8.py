#!/usr/bin/env python3
"""Phase 8 figures and tables: right-preconditioned BiCGStab on the paper's system
(seed-10 hepta-diagonal matrix, N = 1-64 million), standard SpMV, 1 and 2 GPUs.

Run from repro/:  python3 scripts/plot_p8.py
Inputs : results/raw/p8/{f1_solve,f2_fixed,f3_apply,f4_split,f5_accum}.csv, results/raw/p8/nsys/*.sqlite,
         results/raw/p8_check/c2_solve.csv, results/raw/p7/{e1_1gpu,e2_2gpu}.csv (the paper's solver, phase 7)
Outputs: results/plots/fig19..fig24_*.png and results/p8_tables.md
Statistic: median over repetitions (the warm-up solve is never recorded). Iterations executed = k + 1 (the paper
counts from 0). Same palette and chrome as scripts/plot_p7.py.
"""
import sqlite3
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAW = Path("results/raw/p8")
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
MK = dict(marker="o", markeredgecolor=SURFACE, markeredgewidth=1.2, markersize=6)

NS = [1, 2, 4, 8, 16, 32, 64]
PRECS = ["none", "jacobi", "jacobi-nf", "bjs:2", "bjs:4", "poly:2", "poly:4", "poly:8", "isai", "ilu0"]
LABEL = {"none": "none", "jacobi": "Jacobi", "jacobi-nf": "Jacobi, separate kernels",
         "bjs:2": "block-Jacobi, 2 sweeps", "bjs:4": "block-Jacobi, 4 sweeps",
         "poly:2": "polynomial, degree 2", "poly:4": "polynomial, degree 4", "poly:8": "polynomial, degree 8",
         "isai": "ISAI", "ilu0": "ILU(0)", "ilu0-seq": "ILU(0), sequential solves"}
SHORT = {"none": "none", "jacobi": "Jacobi", "jacobi-nf": "Jacobi-sep", "bjs:2": "BJ-2", "bjs:4": "BJ-4",
         "poly:2": "poly-2", "poly:4": "poly-4", "poly:8": "poly-8", "isai": "ISAI", "ilu0": "ILU(0)"}
COLOR = {"none": MUTED, "jacobi": S1, "jacobi-nf": S5, "bjs:2": S4, "bjs:4": S4, "poly:2": S2, "poly:4": S2,
         "poly:8": S2, "isai": S7, "ilu0": S3}
DASH = {"bjs:4": (0, (4, 2)), "poly:4": (0, (4, 2)), "poly:8": (0, (1, 1.5))}


def kernels(p):
    """kernels per preconditioned iteration (counted from the captured WHILE bodies in phase8_check)."""
    if p in ("none", "jacobi"):
        return 8
    if p in ("jacobi-nf", "isai"):
        return 10
    if p.startswith(("bjs", "poly")):
        return 8 + 2 * (int(p.split(":")[1]) + 1)
    return {"ilu0": 20, "ilu0-seq": 12}[p]


def model_pct(p):
    """predicted extra time per iteration over none (PRECONDITIONER_EVALUATION_PLAN.md §5)."""
    if p == "jacobi":
        return 12
    if p == "jacobi-nf":
        return 18
    if p.startswith("bjs"):
        return 9 * int(p.split(":")[1])
    if p.startswith("poly"):
        return 28 * (int(p.split(":")[1]) + 1)
    return {"isai": 25}.get(p)


def load(path, tag=None):
    d = pd.read_csv(path)
    d = d[d.tag != "tag"]
    if tag:
        d = d[d.tag == tag]
    for c in ["N", "gpus", "K", "iters", "executed", "time_ms", "us_per_iter", "relres_true", "relres_rec", "kP", "kR",
              "setup_ms", "pmem_mb", "xnorm", "halo", "ar"]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["M"] = d.N // 1000000
    d["mk"] = d["mode"] + ":" + d.K.astype(int).astype(str)
    return d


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


def e(x):
    return f"{x:.1e}" if x == x else "–"


tables = []
f1 = load(RAW / "f1_solve.csv", "F1")
f2 = load(RAW / "f2_fixed.csv", "F2")
f3 = load(RAW / "f3_apply.csv", "F3")
f4 = load(RAW / "f4_split.csv", "F4")
f5 = load(RAW / "f5_accum.csv", "F5")
c2 = load(Path("results/raw/p8_check/c2_solve.csv"), "C2")
p7 = pd.concat([load(Path("results/raw/p7/e1_1gpu.csv"), "E1"), load(Path("results/raw/p7/e2_2gpu.csv"), "E2")])

t_it = f2.groupby(["M", "gpus", "prec", "mk"]).us_per_iter.median()          # µs per iteration, fixed iterations
t_ap = f3.groupby(["M", "gpus", "prec", "mk"]).us_per_iter.median()          # µs for the two applies of one iteration
sol = f1.groupby(["M", "gpus", "comm", "prec", "mk"]).agg(
    status=("status", "first"), k=("iters", "first"), ex=("executed", "first"), kP=("kP", "first"),
    rr=("relres_true", "first"), t=("time_ms", "median"), setup=("setup_ms", "first"), mem=("pmem_mb", "first"),
    nx=("xhash", "nunique")).reset_index()
paper = p7[(p7.mk == "stream:1") & (p7.comm.isin(["none", "p2p"]))].groupby(["M", "gpus"]).agg(
    k=("iters", "first"), t=("time_ms", "median"), rr=("relres_true", "first"), xn=("xnorm", "first"))


def S(n, g, p, mk="stream:1", comm=None):
    comm = comm or ("none" if g == 1 else "p2p")
    r = sol[(sol.M == n) & (sol.gpus == g) & (sol.comm == comm) & (sol.prec == p) & (sol.mk == mk)]
    return r.iloc[0] if len(r) else None


# ------------------------------------------------------------------ T-2/T-7: convergence (fig19)
rows = ["| preconditioner | GPUs | " + " | ".join(f"{n}M" for n in NS) + " |", "|---|---|" + "---|" * len(NS)]
for g in (1, 2):
    for p in PRECS + ["ilu0-seq"]:
        cells = []
        for n in NS:
            r = S(n, g, p)
            if r is None:
                cells.append("–")
            elif r.status == "ok":
                cells.append(f"**{int(r.ex)} it**, {e(r.rr)}")
            else:
                cells.append(f"{r.status} @ {int(r.ex)}, {r.rr:.3g}")
        rows.append(f"| {LABEL[p]} | {g} | " + " | ".join(cells) + " |")
rows.append("| *paper's solver (accumulating SpMV, paper's rule)* | 1 | "
            + " | ".join(f"stops @ {int(paper.loc[(n, 1)].k) + 1}, {paper.loc[(n, 1)].rr:.3g}" for n in NS) + " |")
tables.append(("T-2. Does the solve converge? Status, iterations executed and true relative residual "
               "‖b − Ax‖/‖b‖ at exit (rule R: stop when ‖r‖/‖b‖ < 1e-6, at most 1000 iterations; stream:1)", rows))

fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for a, g, tag in zip(axs, (1, 2), "AB"):
    x = range(len(NS))
    for p in PRECS:
        ys = [S(n, g, p).rr for n in NS]
        a.plot(x, ys, color=COLOR[p], linestyle=DASH.get(p, "-"), label=LABEL[p], **MK)
    a.plot(x, [paper.loc[(n, g)].rr for n in NS], color=INK, linestyle=(0, (3, 2)), marker="s", markersize=5,
           markeredgecolor=SURFACE, label="paper's solver (stops by its own rule)")
    a.axhline(1e-6, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    a.text(len(NS) - 1, 1.6e-6, "tolerance 1e-6", fontsize=7, color=MUTED, ha="right", va="bottom")
    a.axhline(1.0, color=AXIS, linewidth=1)
    a.set_yscale("log")
    xcat(a)
    a.set_title(f"{tag}. {g} GPU{'s' if g > 1 else ''}: residual left at exit")
axs[0].set_ylabel("true relative residual ‖b − Ax‖ / ‖b‖ at exit")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=7.5)
fig.text(0.01, -0.17, "Standard BiCGStab (SpMV v = A·p), right preconditioning, rule R, at most 1000 iterations. "
         "Above 1 = worse than x = 0. Only ILU(0) reaches the tolerance (1 iteration on 1 GPU, 5–9 on 2 GPUs).\n"
         "Jacobi and Jacobi with separate kernels compute the same thing (lines coincide); on 1 GPU so do block-Jacobi "
         "sweeps and the polynomial of the same degree (the block is the whole matrix).",
         fontsize=7, color=MUTED, ha="left", va="top")
save(fig, "fig19_convergence.png")

# ------------------------------------------------------------------ T-1: setup cost and memory
rows = ["| preconditioner | GPUs | " + " | ".join(f"{n}M" for n in NS) + " | memory at 64M (MB per GPU) |",
        "|---|---|" + "---|" * (len(NS) + 1)]
for p in ["jacobi", "bjs:2", "poly:2", "isai", "ilu0", "ilu0-seq"]:
    for g in (1, 2):
        rows.append(f"| {LABEL[p]} | {g} | " + " | ".join(f"{S(n, g, p).setup:.0f}" for n in NS)
                    + f" | {S(64, g, p).mem:.0f} |")
tables.append(("T-1. Setup time (ms, host-side, timed once per matrix) and device memory added by the preconditioner",
               rows))

# ------------------------------------------------------------------ T-3: cost per iteration (fig20)
rows = ["| N | GPUs | preconditioner | kernels / iteration | t_iter (µs) | of which 2 applies (µs) | rest (µs) | "
        "extra over none | predicted (plan §5) |", "|---|---|---|---|---|---|---|---|---|"]
for n in (1, 16, 64):
    for g in (1, 2):
        b0 = t_it[(n, g, "none", "stream:1")]
        for p in PRECS:
            ti = t_it[(n, g, p, "stream:1")]
            ap = t_ap.get((n, g, "jacobi-nf" if p == "jacobi" else p, "stream:1"))
            ap_s = "fused" if p == "jacobi" else ("–" if ap is None else f"{ap:.0f}")
            rest = "–" if (ap is None or p == "jacobi") else f"{ti - ap:.0f}"
            mp = model_pct(p)
            rows.append(f"| {n}M | {g} | {LABEL[p]} | {kernels(p)} | {ti:.0f} | {ap_s} | {rest} | "
                        f"{100 * (ti / b0 - 1):+.0f}% | {'–' if mp is None else f'+{mp}%'} |")
tables.append(("T-3. Time per iteration (stream:1, fixed iterations) split into the two M⁻¹ applies and the rest", rows))

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3))
n0 = 16
ps = PRECS[1:]
b0 = t_it[(n0, 1, "none", "stream:1")]
x = range(len(ps))
base = [b0 / b0] * len(ps)
extra = [t_it[(n0, 1, p, "stream:1")] / b0 - 1 for p in ps]
a.bar(x, base, width=0.62, color=AXIS, label="unpreconditioned iteration")
a.bar(x, extra, width=0.62, bottom=base, color=[COLOR[p] for p in ps], label="extra: the two M⁻¹ applies")
for i, p in enumerate(ps):
    mp = model_pct(p)
    a.text(i, 1 + extra[i] + 0.12, f"{1 + extra[i]:.1f}×", ha="center", fontsize=7, color=INK2)
    if mp is not None:
        a.plot([i - 0.31, i + 0.31], [1 + mp / 100] * 2, color=INK, linewidth=1.6)
a.plot([], [], color=INK, linewidth=1.6, label="predicted by the plan's cost model")
a.set_xticks(list(x))
a.set_xticklabels([SHORT[p] for p in ps], rotation=30, ha="right")
a.set_ylabel("time per iteration / unpreconditioned")
a.set_title(f"A. Cost of one iteration, N = {n0}M, 1 GPU")
a.legend(loc="upper left", fontsize=7)
for p in PRECS:
    b.plot(range(len(NS)), [t_it[(n, 1, p, "stream:1")] / 1000 for n in NS], color=COLOR[p],
           linestyle=DASH.get(p, "-"), label=LABEL[p], **MK)
b.set_yscale("log")
xcat(b)
b.set_ylabel("time per iteration (ms, log scale)")
b.set_title("B. Time per iteration vs N, 1 GPU")
b.legend(loc="upper left", fontsize=6.5)
note(fig, "Fixed 200 iterations (100 from 16M), stream:1, median of 5 (3 at 64M). Block-Jacobi and polynomial "
          "applies are separate passes over the matrix, not fused with the next SpMV as the cost model assumed.")
save(fig, "fig20_cost_per_iteration.png")

# ------------------------------------------------------------------ T-4: time to solution (fig21)
rows = ["| N | GPUs | paper's solver: iterations, time (ms), residual | ILU(0): iterations | setup (ms) | solve (ms) | "
        "one solve: setup + solve (ms) | per solve, setup shared by 100 solves (ms) | ILU(0) residual |",
        "|---|---|---|---|---|---|---|---|---|"]
tts = {}
for n in NS:
    for g in (1, 2):
        pp = paper.loc[(n, g)]
        best = min((S(n, g, "ilu0", m) for m in ("stream:1", "graph:10", "while:10")), key=lambda r: r.t)
        tts[(n, g)] = (pp.t, best.setup, best.t)
        rows.append(f"| {n}M | {g} | {int(pp.k) + 1}, {pp.t:.0f}, {pp.rr:.2f} | {int(best.ex)} | {best.setup:.0f} | "
                    f"{best.t:.1f} | {best.setup + best.t:.0f} | {best.setup / 100 + best.t:.1f} | {e(best.rr)} |")
tables.append(("T-4. Time to solution: ILU(0) (best mode) vs the paper's unpreconditioned solver (phase 7, stream:1). "
               "The paper's solver stops without solving the system (residual ≈ 1.6–1.8)", rows))

fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
w = 0.27
for a, g, tag in zip(axs, (1, 2), "AB"):
    x = range(len(NS))
    a.bar([i - w - 0.02 for i in x], [tts[(n, g)][0] for n in NS], width=w, color=INK2,
          label="paper's solver (does not solve)")
    a.bar([i for i in x], [tts[(n, g)][1] for n in NS], width=w, color=S4, label="ILU(0) setup (once per matrix)")
    a.bar([i for i in x], [tts[(n, g)][2] for n in NS], width=w, bottom=[tts[(n, g)][1] for n in NS], color=S3,
          label="ILU(0) solve")
    a.bar([i + w + 0.02 for i in x], [tts[(n, g)][2] for n in NS], width=w, color=S3, hatch="///",
          edgecolor=SURFACE, label="ILU(0) solve only (setup reused)")
    a.set_yscale("log")
    xcat(a)
    a.set_title(f"{tag}. {g} GPU{'s' if g > 1 else ''}")
axs[0].set_ylabel("time (ms, log scale)")
axs[0].legend(loc="upper left", fontsize=7)
note(fig, "Paper's solver: phase 7, accumulating SpMV and the paper's stopping rule; it stops with ‖b − Ax‖/‖b‖ ≈ "
          "1.6–1.8. ILU(0): residual 1e-13 to 1e-6. On 2 GPUs ILU(0) is block-wise\n(each GPU factors its own half), "
          "so it needs 5–9 iterations instead of 1. Setup is single-threaded host code per GPU.")
save(fig, "fig21_time_to_solution.png")

# ------------------------------------------------------------------ T-6: graph gain per preconditioner (fig22)
rows = ["| N | GPUs | " + " | ".join(SHORT[p] for p in PRECS) + " |", "|---|---|" + "---|" * len(PRECS)]
for n in NS:
    for g in (1, 2):
        cells = []
        for p in PRECS:
            s_, gr, wh = (t_it[(n, g, p, m)] for m in ("stream:1", "graph:10", "while:10"))
            cells.append(f"{100 * (s_ / gr - 1):+.1f} / {100 * (s_ / wh - 1):+.1f}")
        rows.append(f"| {n}M | {g} | " + " | ".join(cells) + " |")
tables.append(("T-6. Gain over stream:1 (%) of graph:10 / while:10, per preconditioner (fixed iterations)", rows))

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
for g, c, mkr in ((1, S1, "o"), (2, S3, "s")):
    ks = [kernels(p) for p in PRECS]
    gain = [100 * (t_it[(1, g, p, "stream:1")] / t_it[(1, g, p, "graph:10")] - 1) for p in PRECS]
    sav = [t_it[(1, g, p, "stream:1")] - t_it[(1, g, p, "graph:10")] for p in PRECS]
    lab = f"{g} GPU{'s' if g > 1 else ''}"
    a.scatter(ks, gain, color=c, marker=mkr, s=36, label=lab, edgecolor=SURFACE, zorder=3)
    b.scatter(ks, sav, color=c, marker=mkr, s=36, label=lab, edgecolor=SURFACE, zorder=3)
KT = {8: "8\nnone\nJacobi", 10: "10\nJacobi-sep\nISAI", 14: "14\nBJ-2\npoly-2", 18: "18\nBJ-4\npoly-4",
      20: "20\nILU(0)", 26: "26\npoly-8"}
for ax_ in (a, b):
    ax_.set_xticks(list(KT)); ax_.set_xticklabels(list(KT.values()), fontsize=7)
    ax_.set_xlabel("kernels per iteration")
    ax_.axhline(0, color=MUTED, linewidth=1)
    ax_.legend(loc="upper right")
a.set_ylabel("graph:10 gain over stream:1 (%)")
a.set_title("A. Relative gain, N = 1M")
b.set_ylabel("time saved per iteration (µs)")
b.set_title("B. Absolute saving, N = 1M")
fig.text(0.01, -0.06, "Fixed 200 iterations, median of 5. More kernels per iteration give a larger absolute saving (B) but, "
          "because those kernels are long, a smaller relative gain (A).\nOn 2 GPUs the polynomials save less: their "
          "extra halo exchanges are waits that a graph does not remove.",
         fontsize=7, color=MUTED, ha="left", va="top")
save(fig, "fig22_graph_gain.png")

# ------------------------------------------------------------------ T-5: two GPUs (fig23)
rows = ["| preconditioner | " + " | ".join(f"{n}M" for n in NS) + " |", "|---|" + "---|" * len(NS)]
for p in PRECS:
    rows.append(f"| {LABEL[p]} | " + " | ".join(f"{t_it[(n, 1, p, 'stream:1')] / t_it[(n, 2, p, 'stream:1')]:.2f}×"
                                               for n in NS) + " |")
tables.append(("T-5a. Two GPUs vs one: speedup of one iteration (stream:1, P2P)", rows))

sp = f4.groupby(["M", "prec", "mk", "halo", "ar"]).us_per_iter.median()
rows = ["| N | preconditioner | mode | no communication (µs) | + halo (µs) | + all-reduce (µs) | total (µs) | "
        "halo share | all-reduce share |", "|---|---|---|---|---|---|---|---|---|"]
F4P = ["none", "poly:2", "poly:8", "ilu0"]
for n in sorted(f4.M.unique()):
    for p in F4P:
        for m in ("stream:1", "while:10"):
            c0, h, full = sp[(n, p, m, 0, 0)], sp[(n, p, m, 1, 0)], sp[(n, p, m, 1, 1)]
            ha, ar = max(h - c0, 0), max(full - h, 0)
            rows.append(f"| {n}M | {LABEL[p]} | {m} | {c0:.0f} | {ha:.0f} | {ar:.0f} | {full:.0f} | "
                        f"{100 * ha / full:.1f}% | {100 * ar / full:.1f}% |")
tables.append(("T-5b. Where the 2-GPU time goes (fixed iterations, P2P; each kind of communication switched off in "
               "turn, results deliberately wrong)", rows))

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3))
for p in PRECS:
    a.plot(range(len(NS)), [t_it[(n, 1, p, "stream:1")] / t_it[(n, 2, p, "stream:1")] for n in NS], color=COLOR[p],
           linestyle=DASH.get(p, "-"), label=LABEL[p], **MK)
a.axhline(2.0, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
a.text(0, 1.99, "ideal 2×", fontsize=7, color=MUTED, ha="left", va="top")
xcat(a)
a.set_ylabel("2-GPU speedup of one iteration")
a.set_title("A. Two GPUs vs one, per iteration")
a.legend(loc="lower right", fontsize=6.5, ncol=2)
n1 = 1
x = range(len(F4P))
comp = [sp[(n1, p, "stream:1", 0, 0)] for p in F4P]
halo = [max(sp[(n1, p, "stream:1", 1, 0)] - sp[(n1, p, "stream:1", 0, 0)], 0) for p in F4P]
arr = [max(sp[(n1, p, "stream:1", 1, 1)] - sp[(n1, p, "stream:1", 1, 0)], 0) for p in F4P]
tot = [c + h + r for c, h, r in zip(comp, halo, arr)]
b.bar(x, [c / t for c, t in zip(comp, tot)], width=0.6, color=S1, label="computation")
b.bar(x, [h / t for h, t in zip(halo, tot)], width=0.6, bottom=[c / t for c, t in zip(comp, tot)], color=S3,
      edgecolor=SURFACE, label="halo exchanges")
b.bar(x, [r / t for r, t in zip(arr, tot)], width=0.6, bottom=[(c + h) / t for c, h, t in zip(comp, halo, tot)],
      color=S2, edgecolor=SURFACE, label="all-reduces (3 per iteration)")
for i, (h, t) in enumerate(zip(halo, tot)):
    b.text(i, 1.02, f"halo {h:.0f} µs", ha="center", fontsize=7, color=INK2)
b.set_xticks(list(x))
b.set_xticklabels([SHORT[p] for p in F4P])
b.set_ylim(0, 1.12)
b.set_ylabel("share of the 2-GPU iteration")
b.set_title(f"B. Where the 2-GPU time goes, N = {n1}M")
b.legend(loc="lower left", fontsize=7)
note(fig, "P2P over NVLink. B: stream:1, fixed iterations, each kind of communication switched off in turn. The "
          "polynomial needs one halo exchange per term on the global matrix\n(2 + 2(d+1) per iteration); block-Jacobi "
          "and ILU(0) work on each GPU's own block and add none.")
save(fig, "fig23_two_gpus.png")

# ------------------------------------------------------------------ ILU(0) triangular solves (fig24)
rows = ["| N | GPUs | parallel (chunked) solves: 2 applies (µs) | sequential solves: 2 applies (µs) | ratio |",
        "|---|---|---|---|---|"]
for n in NS:
    for g in (1, 2):
        pa, se = t_ap[(n, g, "ilu0", "stream:1")], t_ap[(n, g, "ilu0-seq", "stream:1")]
        rows.append(f"| {n}M | {g} | {pa:.0f} | {se:.0f} | {se / pa:.0f}× |")
tables.append(("T-9. ILU(0) apply: chunked parallel triangular solves vs one GPU thread per solve "
               "(--apply-only; two applies = four triangular solves)", rows))


def kernel_breakdown(stem):
    db = sqlite3.connect(RAW / "nsys" / f"{stem}.sqlite")
    s, e_ = db.execute("SELECT start, end FROM NVTX_EVENTS WHERE text IS NOT NULL ORDER BY start DESC LIMIT 1").fetchone()
    out = dict(db.execute("SELECT s.value, SUM(k.end - k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s "
                          "ON s.id = k.shortName WHERE k.start >= ? AND k.end <= ? GROUP BY s.value", (s, e_)).fetchall())
    span = e_ - s
    db.close()
    return {k: v / 50 / 1e3 for k, v in out.items()}, span / 50 / 1e3     # µs per iteration (50 iterations)


GROUPS = [("SpMV (2)", ("k_spmv",), S1), ("vector updates", ("k_p", "k_p_pc", "k_s", "k_s_pc", "k_xr", "k_xr_pc"), S5),
          ("reductions", ("k_reduce",), S4), ("Jacobi scaling", ("k_scale",), S7),
          ("triangular: chunk solves", ("k_tr_part",), S6), ("triangular: scan of chunk starts", ("k_tr_scan",), S2),
          ("triangular: final pass", ("k_tr_fin",), S3)]
nsrows = ["| configuration | iteration (µs) | GPU busy | " + " | ".join(g for g, _, _ in GROUPS) + " |",
          "|---|---|---|" + "---|" * len(GROUPS)]
bd = {}
for p in ("none", "jacobi-nf", "ilu0"):
    for m in ("streamK1", "graphK10"):
        f = RAW / "nsys" / f"n1M_{p}-{m}_g1.sqlite"
        if f.exists():
            k_, span = kernel_breakdown(f.stem)
            vals = [sum(v for kk, v in k_.items() if kk in px) for _, px, _ in GROUPS]
            bd[(p, m)] = vals
            nsrows.append(f"| {LABEL[p]}, {m.replace('K', ':')} | {span:.0f} | {100 * sum(vals) / span:.0f}% | "
                          + " | ".join(f"{v:.0f}" if v else "–" for v in vals) + " |")
tables.append(("T-10. Nsight Systems, N = 1M, 1 GPU: GPU time per iteration by kernel group (µs)", nsrows))

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
for g, c, ls in ((1, S3, "-"), (2, S3, (0, (4, 2)))):
    a.plot(range(len(NS)), [t_ap[(n, g, "ilu0", "stream:1")] / 1000 for n in NS], color=c, linestyle=ls,
           label=f"chunked parallel solves, {g} GPU{'s' if g > 1 else ''}", **MK)
    a.plot(range(len(NS)), [t_ap[(n, g, "ilu0-seq", "stream:1")] / 1000 for n in NS], color=S2, linestyle=ls,
           label=f"one GPU thread per solve, {g} GPU{'s' if g > 1 else ''}", **MK)
a.set_yscale("log")
xcat(a)
a.set_ylabel("two ILU(0) applies (ms, log scale)")
a.set_title("A. ILU(0) apply: parallel vs sequential")
a.legend(loc="center right", fontsize=7)
cfg = [("none", "streamK1"), ("jacobi-nf", "streamK1"), ("ilu0", "streamK1")]
bottom = [0.0] * len(cfg)
for j, (gname, _, col) in enumerate(GROUPS):
    vals = [bd[c_][j] for c_ in cfg]
    if any(vals):
        b.bar(range(len(cfg)), vals, bottom=bottom, width=0.55, color=col, label=gname, edgecolor=SURFACE,
              linewidth=0.8)
        bottom = [x_ + v for x_, v in zip(bottom, vals)]
b.set_xticks(range(len(cfg)))
b.set_xticklabels([LABEL[p] for p, _ in cfg])
b.set_ylabel("GPU time per iteration (µs)")
b.set_title("B. Where one iteration's GPU time goes, N = 1M")
b.legend(loc="upper left", fontsize=7)
note(fig, "A: --apply-only, fixed iterations. Both versions use the same factors and give the same result to ~1e-11. "
          "B: Nsight Systems, 50 iterations, stream:1, 1 GPU.")
save(fig, "fig24_ilu0_solves.png")

# ------------------------------------------------------------------ T-7: graph capture and determinism; T-8: paper's SpMV
rows = ["| preconditioner | GPUs | comm | modes run (N = 1M) | outcome | distinct solutions across modes |",
        "|---|---|---|---|---|---|"]
for (p, g, cm), grp in c2.groupby(["prec", "gpus", "comm"], sort=False):
    run = grp[grp.status != "unsupported"]
    miss = sorted(set(grp[grp.status == "unsupported"].mk))
    rows.append(f"| {LABEL[p]} | {g} | {cm} | {', '.join(sorted(set(run.mk)))}"
                + (f" ({', '.join(miss)}: cannot be built with NCCL)" if miss else "")
                + f" | {', '.join(sorted(set(run.status)))} | {run.xhash.nunique()} |")
il = f1[(f1.prec == "ilu0") & (f1.status == "ok")].groupby(["M", "gpus", "comm"]).xhash.nunique()
rows.append(f"| ILU(0), all 7 sizes (F1) | 1, 2 | none, p2p, nccl | stream:1, graph:10, while:10 | ok | "
            f"{il.max()} per (N, GPUs, comm) |")
tables.append(("T-7. Every preconditioner runs in every execution mode, including the single WHILE graph, with "
               "bit-identical results across modes (check job 47083; F1 for ILU(0) at all sizes)", rows))

rows = ["| N | GPUs | preconditioner | stops (paper's rule) after | ‖x‖ | true residual | standard SpMV, rule R |",
        "|---|---|---|---|---|---|---|"]
for _, r in f5.sort_values(["M", "gpus"]).iterrows():
    s_ = S(r.M, r.gpus, r.prec)
    std = "–" if s_ is None else (f"{int(s_.ex)} it, {e(s_.rr)}" if s_.status == "ok" else f"{s_.status}, {s_.rr:.3g}")
    stop = f"{int(r.executed)} it" if r.status == "ok" else f"never ({r.status} 1000)"
    rows.append(f"| {r.M}M | {r.gpus} | {LABEL[r.prec]} | {stop} | {r.xnorm:.6g} | {r.relres_true:.3g} | {std} |")
tables.append(("T-8. The paper's variant (accumulating SpMV, paper's stopping rule) with each preconditioner", rows))

with open("results/p8_tables.md", "w") as f:
    f.write("# Phase 8 tables — preconditioned BiCGStab on the paper's system\n\nGenerated by `scripts/plot_p8.py` "
            "from `results/raw/p8/` (job 47093), `results/raw/p8_check/` (job 47083) and `results/raw/p7/`. Medians "
            "over repetitions; iterations executed = k + 1.\n\n")
    for title, rr in tables:
        f.write(f"## {title}\n\n" + "\n".join(rr) + "\n\n")
print("wrote results/p8_tables.md")
