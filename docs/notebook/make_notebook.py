"""Generate repro/notebook/BiCGStab_Reproduction.ipynb (run once; the notebook is the deliverable)."""
import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


# =====================================================================================
md(r"""
# Reproducing *Intra-GPU Concurrency in BiCGStab Solvers* (Khan, *Computation* 14:110, 2026)

**COE-509 Massively Parallel Systems and Algorithms — Term Project, KFUPM**

This notebook walks through the full reproduction of the paper, one step per cell. Each step has a short explanation (what and why) followed by the code that does it.

| § | Step |
|---|---|
| 0 | Configuration and helpers |
| 1 | What the paper claims |
| 2 | Hardware: the same machine as the paper |
| 3 | The authors' code: the parts that matter |
| 4 | Our patches (all opt-in; upstream untouched) |
| 5 | Building the binaries |
| 6 | Sanity check and the missing random seed |
| 7 | CPU results: Table 7 and Fig 3 |
| 8 | OpenMP thread scaling: Fig 4 |
| 9 | GPU results: Table 7, Fig 5 and Fig 9 |
| 10 | CUDA streams: why the 10–20 % gain does not appear |
| 11 | **New experiment: the prefetching issue addressed** |
| 12 | Table 8 and the one-time cuBLAS start-up cost |
| 13 | Correctness findings |
| 14 | Where and why the exact results could not be replicated |
| 15 | **Beyond reproduction: removing the serialization** (Phase 5) |
| 16 | **Kernel fusion, atomic-free SpMV and CUDA Graphs** (Phase 6) |

**Two ways to run it:**
- `RUN_ON_CLUSTER = False` (default, for presentation): every cell uses the results we already measured on the cluster, so the notebook runs end to end in under a minute.
- `RUN_ON_CLUSTER = True`: the same cells re-run each experiment on the paper-equivalent node `jrcai16` through Slurm. The full set takes about 10 hours of node time.
""")

# ------------------------------------------------------------------------------- §0
md(r"""
## 0. Configuration and helpers

- `node(cmd)` runs a shell command on `jrcai16` (RTX A4500 + i9-10900X) with exclusive access:
  - directly with `srun` when the notebook runs on the cluster;
  - via `ssh slurm srun …` when it runs on a laptop.
- `pull()` copies results back when running remotely.
- Plot styling uses a fixed, colour-blind-validated palette.
""")
code(r"""
import os, re, shlex, shutil, sqlite3, subprocess, statistics as st
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

RUN_ON_CLUSTER = False            # True = re-run experiments on jrcai16 (hours); False = use measured results
ROOT   = Path("..").resolve()     # the repro/ directory
RAW    = ROOT / "results" / "raw"
UPSTREAM = ROOT.parent / "bicgstab" / "code"
REMOTE_DIR = "~/coe509/repro"     # same layout on the cluster
NODE = ["-p", "A4500", "-w", "jrcai16", "--exclusive", "--gres=gpu:1"]
ENV  = "export PATH=/usr/local/cuda/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda/lib64"

def node(cmd, time="01:00:00"):
    '''Run `cmd` (bash) on jrcai16 from the repro/ directory; stream its output.'''
    inner = f"cd {REMOTE_DIR} && {ENV} && {cmd}"
    srun = ["srun", *NODE, "-t", time, "bash", "-lc", inner]
    if shutil.which("srun"):     # notebook is running on the cluster
        env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}  # new allocation
        subprocess.run(srun, env=env, check=True)
    else:                        # notebook is running on a laptop
        subprocess.run(["ssh", "slurm", shlex.join(srun)], check=True)

def read_runs(path, names=None):
    '''Read the programs' CSV output. The last field (check_result's message) may itself contain a comma.'''
    lines = [l for l in Path(path).read_text().splitlines() if l.strip()]
    if names is None: names, lines = lines[0].split(","), lines[1:]
    df = pd.DataFrame([[v.strip() for v in l.split(",", len(names) - 1)] for l in lines], columns=names)
    for c in df.columns:
        try: df[c] = pd.to_numeric(df[c])
        except ValueError: pass
    return df

def pull():
    if not shutil.which("srun"):
        subprocess.run(["rsync", "-az", "--exclude", "p3_profiles", f"slurm:{REMOTE_DIR[2:]}/results/raw/", f"{RAW}/"], check=True)

# plotting style: validated categorical palette, fixed order
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
SURF, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "axes.titlelocation": "left", "axes.titleweight": "semibold", "axes.titlesize": 11,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 110})
NS = [1, 2, 4, 8, 16, 32, 64]
print("mode:", "RE-RUN ON CLUSTER" if RUN_ON_CLUSTER else "measured results", "| repro dir:", ROOT)
""")

# ------------------------------------------------------------------------------- §1
md(r"""
## 1. What the paper claims

The paper solves a hepta-diagonal sparse system with BiCGStab in four ways: single-thread CPU, OpenMP CPU, GPU without streams, and GPU with 5 CUDA streams. Its headline claims:
- GPU up to **30×** faster than one CPU thread, and up to **5×** faster than the best OpenMP configuration.
- CUDA streams give an extra **10–20 %**.

Table 7 of the paper is our main target:
""")
code(r"""
paper = pd.DataFrame({
    "N (M)":            [1, 2, 4, 8, 16],
    "iterations":       [172, 197, 223, 291, 325],
    "CPU (s)":          [4.960, 11.585, 26.459, 68.235, 152.892],
    "GPU no-streams (s)": [0.202, 0.404, 0.841, 2.094, 4.543],
    "GPU streams (s)":  [0.168, 0.357, 0.774, 1.974, 4.361]}).set_index("N (M)")
paper["streams gain"] = (1 - paper["GPU streams (s)"] / paper["GPU no-streams (s)"]).map("{:.1%}".format)
paper["GPU vs CPU"]   = (paper["CPU (s)"] / paper["GPU streams (s)"]).map("{:.1f}×".format)
paper
""")
md(r"""
Even before running anything, the paper's own numbers show that the streams gain **shrinks** as N grows (16.8 % → 4.0 %). Section 5.5 of the paper says the opposite.
""")

# ------------------------------------------------------------------------------- §2
md(r"""
## 2. Hardware: the same machine as the paper

The paper's Table 6 lists an NVIDIA RTX A4500 (20 GB, sm_86), driver 550.90.07, CUDA 12.4, and an Intel i9-10900X (10 cores / 20 threads). The cluster node `jrcai16` matches exactly.

The A4500 partition is **heterogeneous** (`jrcai15` has an AMD Threadripper), so every CPU *and* GPU run is pinned to `jrcai16`.
""")
code(r"""
if RUN_ON_CLUSTER:
    node("hostname; lscpu | grep -E 'Model name|^CPU\\(s\\)'; "
         "nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv; nvcc --version | tail -1",
         time="00:05:00")
else:  # environment block recorded by the first job (35333)
    log = (RAW / "phase1_35333.log").read_text().split("### BUILD")[0]
    print(log)
""")

# ------------------------------------------------------------------------------- §3
md(r"""
## 3. The authors' code: the parts that matter

The repository (`github.com/Research-Resources/bicgstab`) has two programs:
- `bicgstab_clean.cu`: the sequential CPU, GPU and GPU-with-streams solvers;
- `bicgstab_openmp.c`: the sequential and OpenMP solvers.

The excerpts below are the four pieces that explain every result in this notebook.
""")
code(r"""
cu  = (UPSTREAM / "bicgstab_clean.cu").read_text().splitlines()
omp = (UPSTREAM / "bicgstab_openmp.c").read_text().splitlines()
def show(lines, a, b, title):
    print(f"── {title} (lines {a}–{b}) " + "─" * 20)
    for i in range(a - 1, b): print(f"{i+1:4d}  {lines[i]}")
    print()

show(cu, 10, 12,  "bicgstab_clean.cu: variants are hard-coded #defines")
show(cu, 157, 179, "bicgstab_clean.cu: SpMV kernel (scatter + atomicAdd) and its wrapper (device-wide sync)")
show(cu, 508, 532, "bicgstab_clean.cu: init() fills A and b with rand(), with NO srand()")
show(omp, 456, 458, "bicgstab_openmp.c: init() DOES call srand(10)")
""")
md(r"""
**What these excerpts tell us:**

1. **Variants are fixed at compile time.** As shipped, only the streams solver is compiled in. To get the "no-streams" and "CPU" columns, the source has to be edited.
2. **The SpMV wrapper calls `cudaDeviceSynchronize()` after every launch.** That serializes all streams twice per iteration, and it is the main reason streams cannot overlap much (§10).
3. **The GPU program never seeds `rand()`, while the OpenMP program uses `srand(10)`.** So the GPU and CPU programs solve *different* random systems (§6).
4. The matrix is random and not diagonally dominant, so convergence depends on the exact random numbers.

Next, the streams solver. These are tasks T6–T9 from the paper's Table 5:
""")
code(r"""
show(cu, 367, 380, "bicgstab_clean.cu: streams solver, tasks T6-T9")
""")
md(r"""
- T7 (copy `r → tmp`) runs on stream `s4`, and T8 (`tmp += β·p`) on stream `s2`, with **no event between them**. T8 can therefore read `tmp` while T7 is still writing it. This is a race; it shows up in the traces in §10.
- Every `cublasDdot` returns its result into a host variable (host-pointer mode), so it **blocks the CPU** until the dot product finishes. That happens 5 times per iteration.
""")

# ------------------------------------------------------------------------------- §4
md(r"""
## 4. Our patches (all opt-in; upstream untouched)

All patches are opt-in. **The default build behaves exactly like upstream**: same iteration counts, and the same ‖x‖ to 6 decimals.

| Patch | Flag | Purpose |
|---|---|---|
| 01 | `-DDISABLE_CUDA_STREAMS`, `-DWITH_SEQUENTIAL`, `-DDISABLE_PREFETCHING` | Select the paper's variants without editing source |
| 02 | `-DSEED=10` | Seed `rand()` in the GPU program like the OpenMP program |
| 03 | `SKIP_SEQ=1` (env) | OpenMP thread sweeps without re-running the sequential solver each time |
| 04 | `-DFIX_PREFETCH` | Prefetch A, b, x to the GPU right before the timed solve (§11) |

The cumulative diff of the CUDA source:
""")
code(r"""
print(subprocess.run(["diff", "-u", str(UPSTREAM / "bicgstab_clean.cu"), str(ROOT / "src" / "bicgstab_clean.cu")],
                     capture_output=True, text=True).stdout)
""")

# ------------------------------------------------------------------------------- §5
md(r"""
## 5. Building the binaries

`scripts/build.sh` compiles everything on the GPU node (the login node has no `nvcc`):
- the unmodified upstream build, as a control;
- the GPU variants with the paper's seed;
- the prefetch-fixed variants;
- the OpenMP program.

The flags are the authors' own: `nvcc -arch=sm_86 -O3` and `gcc -O3 -fopenmp`.
""")
code(r"""
print((ROOT / "scripts" / "build.sh").read_text())
if RUN_ON_CLUSTER:
    node("WITH_SEED10=1 WITH_FIX=1 bash scripts/build.sh", time="00:15:00")
""")

# ------------------------------------------------------------------------------- §6
md(r"""
## 6. Sanity check and the missing random seed

First run at N = 1M, comparing:
- the upstream build;
- our default build;
- the builds with `-DSEED=10`.

The output format is `iterations, ‖x‖, time in ms`.
""")
code(r"""
if RUN_ON_CLUSTER:
    node("for b in upstream_gpu_streams gpu_streams gpu_streams_s10 gpu_nostreams_s10; do "
         "echo -n \"$b,\"; ./bin/$b 1000000; done; ./bin/omp 1000000 10", time="00:10:00")
else:
    p1  = (RAW / "phase1_35333.log").read_text()
    p1b = (RAW / "phase1b_35335.log").read_text()
    pick = lambda txt, pat: next(l for l in txt.splitlines() if re.match(pat, l))
    print("upstream build (no srand → seed 1):", pick(p1,  r"upstream_gpu_streams,run1"))
    print("our default build (seed 1)        :", pick(p1,  r"gpu_streams,run1"))
    print("with -DSEED=10                    :", pick(p1b, r"1000000,gpu_streams_s10,run1"))
    print("OpenMP program (srand(10))        :", pick(p1,  r"1000000,10,"))
""")
md(r"""
- **Result:** the published GPU program converges in **146** iterations; the paper reports **172**. With `-DSEED=10` the GPU gives exactly 172, the same as the OpenMP program.
- **Conclusion:** the paper's GPU runs used a seeded version of the code that is not in the repository. Every GPU result below uses `-DSEED=10`.
- Run on macOS, whose `rand()` differs, the same code does not even converge at 2M. The results are tied to glibc on Linux.
""")

# ------------------------------------------------------------------------------- §7
md(r"""
## 7. CPU results: Table 7 and Fig 3

`bin/omp N 16` runs the sequential solver and then OpenMP with 16 threads. We ran 5 times per N (job 35356), matching the paper's protocol.
""")
code(r"""
if RUN_ON_CLUSTER:
    node("echo 'run,N,threads,seq_iter,seq_err,seq_ms,omp_iter,omp_err,omp_ms,check' > results/raw/p3_cpu5.csv; "
         "for r in 1 2 3 4 5; do for N in 1000000 2000000 4000000 8000000 16000000 32000000 64000000; do "
         "echo \"$r,$(./bin/omp $N 16)\" >> results/raw/p3_cpu5.csv; done; done", time="05:00:00")
    pull()
cpu = read_runs(RAW / "p3_cpu5.csv")
cpu["N (M)"] = cpu.N // 10**6
g = cpu.groupby("N (M)")
cpu_t = pd.DataFrame({"iterations": g.seq_iter.first(),
                      "CPU seq mean (s)": g.seq_ms.mean() / 1e3,
                      "CV": (g.seq_ms.std() / g.seq_ms.mean()).map("{:.2%}".format),
                      "OMP-16 mean (s)": g.omp_ms.mean() / 1e3})
cpu_t["paper CPU (s)"] = paper["CPU (s)"]
cpu_t["vs paper"] = (cpu_t["CPU seq mean (s)"] / cpu_t["paper CPU (s)"] - 1).map(lambda v: "—" if pd.isna(v) else f"{v:+.1%}")
cpu_t.round(3)
""")
code(r"""
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
x = range(len(NS))
a.plot(x, cpu_t["CPU seq mean (s)"], color=S1, marker="o", label="ours (mean of 5)")
pi = [i for i, n in enumerate(NS) if n in paper.index]
a.scatter(pi, paper["CPU (s)"], marker="D", s=60, facecolor="none", edgecolor=S2, linewidth=1.5, label="paper Table 7", zorder=3)
a.set_yscale("log"); a.set_xticks(x, [f"{n}M" for n in NS]); a.set_ylabel("seconds (log)"); a.set_title("Sequential CPU time"); a.legend()
b.bar(x, cpu_t["iterations"], color=S1, width=0.6)
for i, v in enumerate(cpu_t["iterations"]): b.text(i, v + 4, str(v), ha="center", fontsize=8, color=INK2)
b.set_xticks(x, [f"{n}M" for n in NS]); b.set_title("Iterations (peak at 16M, as in the paper)")
plt.tight_layout(); plt.show()
""")
md(r"""
- **Sequential CPU time:** within **±2 %** of Table 7. Run-to-run variation (CV) is ≤ 0.55 %, so the paper's "≤ 1 % variance" holds.
- **Iterations:** identical to the paper.
""")

# ------------------------------------------------------------------------------- §8
md(r"""
## 8. OpenMP thread scaling: Fig 4

We ran 1–32 threads × 1M–64M × 5 runs (job 35357; 16-thread values come from §7). Because `SKIP_SEQ=1` (patch 03) is set, the sequential solver is not repeated on every call.
""")
code(r"""
if RUN_ON_CLUSTER:
    node("export SKIP_SEQ=1; echo 'run,N,threads,seq_iter,seq_err,seq_ms,omp_iter,omp_err,omp_ms,check' > results/raw/p3_threads.csv; "
         "for r in 1 2 3 4 5; do for t in 1 2 4 8 10 20 32; do for N in 1000000 2000000 4000000 8000000 16000000 32000000 64000000; do "
         "echo \"$r,$(./bin/omp $N $t)\" >> results/raw/p3_threads.csv; done; done; done", time="08:00:00")
    pull()
thr = pd.concat([read_runs(RAW / "p3_threads.csv"), cpu.drop(columns="N (M)")])
thr["N (M)"] = thr.N // 10**6
t_mean = thr.groupby(["threads", "N (M)"]).omp_ms.mean().unstack()
speedup = (t_mean.loc[1] / t_mean)
speedup.style.format("{:.2f}×").background_gradient(cmap="Blues", axis=None)
""")
code(r"""
T = list(speedup.index); x = range(len(T))
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.fill_between(x, speedup.min(axis=1), speedup.max(axis=1), color=S1, alpha=.18, lw=0, label="range over N")
ax.plot(x, speedup.mean(axis=1), color=S1, marker="o", label="mean over N")
ax.plot(x, [min(t, 10) for t in T], color=MUTED, ls="--", lw=1, label="ideal (10 physical cores)")
ax.set_xticks(x, T); ax.set_xlabel("threads"); ax.set_ylabel("speedup vs 1 thread")
ax.set_title("OpenMP plateaus near 6×, drops at 32 threads"); ax.legend(); plt.show()
""")
md(r"""
- **Matches the paper:** speedup is sub-linear and plateaus at about **6×** around 10–16 threads, then drops at 32 threads (the node has 20 hardware threads).
- **Small difference:** our peak is at 20 threads, about 3 % above 16. Likely causes are the compiler (we used GCC 11.4; the paper used NVHPC `nvc`) and the OpenMP runtime.
""")

# ------------------------------------------------------------------------------- §9
md(r"""
## 9. GPU results: Table 7, Fig 5 and Fig 9

Both GPU variants, seed 10, 1M–64M: one warm-up run plus 5 timed runs each (job 35337). Times come from the code's own CUDA-event timer.
""")
code(r"""
if RUN_ON_CLUSTER:
    node("echo 'N,variant,run,iter,err,ms' > results/raw/sweep_gpu_35337.csv; "
         "for N in 1000000 2000000 4000000 8000000 16000000 32000000 64000000; do ./bin/gpu_streams_s10 $N >/dev/null; "
         "for b in gpu_nostreams_s10 gpu_streams_s10; do for r in 1 2 3 4 5; do "
         "echo \"$N,$b,$r,$(./bin/$b $N)\" >> results/raw/sweep_gpu_35337.csv; done; done; done", time="01:00:00")
    pull()
gpu = pd.read_csv(RAW / "sweep_gpu_35337.csv"); gpu["N (M)"] = gpu.N // 10**6
gm = gpu.pivot_table(index="N (M)", columns="variant", values="ms", aggfunc="mean") / 1e3
t7 = pd.DataFrame({"iter": gpu.groupby("N (M)").iter.first(),
                   "no-streams (s)": gm.gpu_nostreams_s10, "streams (s)": gm.gpu_streams_s10})
t7["streams gain"] = 1 - t7["streams (s)"] / t7["no-streams (s)"]
t7["paper gain"] = 1 - paper["GPU streams (s)"] / paper["GPU no-streams (s)"]
t7["GPU vs CPU seq"] = cpu_t["CPU seq mean (s)"] / t7["streams (s)"]
t7["GPU vs OMP-16"] = cpu_t["OMP-16 mean (s)"] / t7["streams (s)"]
t7.style.format({"no-streams (s)": "{:.3f}", "streams (s)": "{:.3f}", "streams gain": "{:+.1%}",
                 "paper gain": lambda v: "—" if pd.isna(v) else f"{v:.1%}", "GPU vs CPU seq": "{:.1f}×", "GPU vs OMP-16": "{:.1f}×"})
""")
code(r"""
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6)); x = range(len(NS))
a.plot(x, t7["GPU vs CPU seq"], color=S2, marker="o"); a.set_ylim(0, 42)
for i in (0, len(NS) - 1): a.text(i, t7["GPU vs CPU seq"].iloc[i] + 1.2, f"{t7['GPU vs CPU seq'].iloc[i]:.1f}×", ha="center", fontsize=8, color=INK2)
a.set_xticks(x, [f"{n}M" for n in NS]); a.set_title("Fig 5: GPU speedup over 1 CPU thread"); a.set_ylabel("speedup")
cit = cpu_t["OMP-16 mean (s)"] / cpu_t["iterations"]; git = t7["streams (s)"] / t7["iter"]
b.plot(x, cit, color=S1, marker="o", label="OpenMP 16 threads"); b.plot(x, git, color=S2, marker="o", label="GPU (streams)")
b.set_yscale("log"); b.set_xticks(x, [f"{n}M" for n in NS]); b.set_ylabel("s / iteration (log)")
b.set_title(f"Fig 9: at 64M  OMP {cit.iloc[-1]:.3f} s, GPU {git.iloc[-1]:.3f} s"); b.legend()
plt.tight_layout(); plt.show()
""")
md(r"""
Against the paper:
- **Iteration counts:** exact.
- **GPU speedup:** 25–36.5× over one CPU thread (paper: 30–35×) and 4–6× over OpenMP-16 (paper: up to 5×).
- **Fig 9 bounds at 64M:** OpenMP > 0.3 s and GPU < 0.06 s per iteration both hold.
- **CUDA streams:** the gain column is essentially **zero at every N**. §10 and §11 explain why.
""")

# ------------------------------------------------------------------------------- §10
md(r"""
## 10. CUDA streams: why the 10–20 % gain does not appear

A streams version can only save time while kernels from *different* streams run at the same moment. We traced both variants with Nsight Systems (job 35348) and measured that overlap directly from the kernel timestamps.
""")
code(r"""
def kernel_stats(path):
    db = sqlite3.connect(path); s = dict(db.execute("SELECT id, value FROM StringIds"))
    ks = [(a, b, sid, s[n]) for a, b, sid, n in db.execute(
          "SELECT start, end, streamId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")]
    t0 = next(k[0] for k in ks if k[3].startswith("mat_vec")); ks = [k for k in ks if k[0] >= t0]
    summed = sum(b - a for a, b, *_ in ks); busy = 0; cs = ce = None
    for a, b, *_ in ks:
        if ce is None or a > ce:
            busy += (ce - cs) if ce else 0; cs, ce = a, b
        else: ce = max(ce, b)
    busy += ce - cs; window = max(k[1] for k in ks) - t0
    sync = db.execute("SELECT SUM(r.end - r.start) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id "
                      "WHERE s.value LIKE 'cudaDeviceSynchronize%' AND r.start >= ?", (t0,)).fetchone()[0]
    return {"kernels": len(ks), "overlap % of kernel time": 100 * (summed - busy) / summed,
            "GPU idle %": 100 * (1 - busy / window), "cudaDeviceSynchronize (ms)": sync / 1e6}, ks

NSYS = RAW / "p2_35348" / "nsys"
rows = {}
for f in ["gpu_streams_s10_1M", "gpu_nostreams_s10_1M", "gpu_streams_s10_16M", "gpu_nostreams_s10_16M"]:
    rows[f.replace("gpu_", "").replace("_s10", "")], _ = kernel_stats(NSYS / f"{f}.sqlite")
pd.DataFrame(rows).T.round(2)
""")
code(r"""
_, ks = kernel_stats(NSYS / "gpu_streams_s10_1M.sqlite")
sp = [k[0] for k in ks if k[3].startswith("mat_vec")]; t0, t1 = sp[100], sp[106]
win = [k for k in ks if t0 - 60_000 <= k[0] < t1]
col = {"mat_vec_hepta_cuda_kernel": S1, "axpy_kernel_val": S2, "copy_kernel": S3, "dot_kernel": S4, "reduce_1Block_kernel": S5}
lanes = {sid: i for i, sid in enumerate(sorted({k[2] for k in win}))}
fig, ax = plt.subplots(figsize=(11, 2.6))
for a, b, sid, n in win:
    ax.broken_barh([((a - win[0][0]) / 1e3, (b - a) / 1e3)], (lanes[sid] - .3, .6), facecolor=col.get(n, MUTED), edgecolor=SURF, lw=.6)
ax.set_yticks(range(len(lanes)), [f"s{i+1}" for i in range(len(lanes))]); ax.invert_yaxis()
ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_xlabel("µs")
ax.set_title("3 iterations at 1M: kernels rarely run on two streams at once")
ax.legend([plt.matplotlib.patches.Patch(color=c) for c in col.values()], ["SpMV", "axpy", "copy", "dot", "reduce"],
          ncol=5, loc="upper center", bbox_to_anchor=(.5, -.35)); plt.show()
""")
md(r"""
- **Only 1.8 % (1M) and 0.26 % (16M) of kernel time overlaps across streams.** That is the most streams could ever save in this code.
- **What blocks overlap:** `cudaDeviceSynchronize()` after every SpMV, and 5 host-blocking dot products per iteration.
- **The overlap that does exist** is copy/axpy pairs. Two of those pairs are the data races: T8 ∥ T7 on `tmp`, and T16 ∥ T14 on `s`.

So where did the paper's 10–20 % come from? The paper's *no-streams* times are 4–7 % **slower** than ours, while its *streams* times match ours. Something made the paper's no-streams runs slower. §11 tests the suspect: managed-memory page migration.
""")

# ------------------------------------------------------------------------------- §11
md(r"""
## 11. New experiment: the prefetching issue addressed

**Background.** A, b and x are allocated with `cudaMallocManaged` (unified memory) and filled on the CPU. The upstream code then calls `cudaMemPrefetchAsync` once at start-up to move them to the GPU. In two configurations, some of that data is on the CPU when the timed GPU solve starts, and the GPU has to migrate pages on demand *inside* the timer:

| Build | What happens |
|---|---|
| `def` (upstream default) | prefetched once at start-up → data already on the GPU |
| `seq` (`-DWITH_SEQUENTIAL`) | the CPU solver runs first and pulls A, b, x back to the CPU → GPU solve page-faults |
| `nopf` (`-DDISABLE_PREFETCHING`) | never prefetched → GPU solve page-faults on first touch |

**The fix (patch 04, `-DFIX_PREFETCH`).** Immediately before the timed solve, prefetch A, b and x to the GPU and synchronize, whatever ran before:

```c
cudaMemPrefetchAsync(A_hepta, n*7*sizeof(TYPE), deviceID);
cudaMemPrefetchAsync(b, n*sizeof(TYPE), deviceID);
cudaMemPrefetchAsync(x_hepta_cuda, n*sizeof(TYPE), deviceID);
cudaDeviceSynchronize();
```

**The experiment (job `exp_prefetch.sbatch`):** {def, seq, nopf} × {original, fixed} × {no-streams, streams}.
- **(A)** Count GPU page faults with Nsight Systems at 1M.
- **(B)** Time def and nopf for 1M–64M, 5 runs each.
- **(C)** Time seq for 1M–16M, 3 runs each (every run also executes the CPU solver).

**What we expect if migration explains the paper:**
- Without the fix, `seq` and `nopf` are slower than `def`, and land on the paper's no-streams numbers.
- With the fix, all three builds give the same time.
- In every case, streams vs no-streams stays at about 0 %.
""")
code(r"""
if RUN_ON_CLUSTER:
    node("sbatch --wait scripts/exp_prefetch.sbatch", time="00:05:00")   # submits the batch job and waits (~1.5 h)
    pull()
PF = RAW / "exp_prefetch"

# (A) GPU page faults recorded by Nsight Systems inside the timed GPU solve (1M, no-streams)
def gpu_faults(path):
    db = sqlite3.connect(path); names = dict(db.execute("SELECT id, value FROM StringIds"))
    t0 = next(a for a, n in db.execute("SELECT start, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")
              if names[n].startswith("cuda_init"))                      # first kernel of the timed solve
    has = db.execute("SELECT 1 FROM sqlite_master WHERE name='CUDA_UM_GPU_PAGE_FAULT_EVENTS'").fetchone()
    if not has: return {"GPU fault events": 0, "pages faulted": 0}
    ev, pages = db.execute("SELECT COUNT(*), COALESCE(SUM(numberOfPageFaults), 0) FROM CUDA_UM_GPU_PAGE_FAULT_EVENTS "
                           "WHERE start >= ?", (t0,)).fetchone()
    return {"GPU fault events": ev, "pages faulted": pages}
pf = pd.DataFrame({f"{b} / {f}": gpu_faults(PF / "nsys" / f"pf_{b}_{f}_1M.sqlite")
                   for b in ["def", "seq", "nopf"] for f in ["orig", "fix"]}).T
pf
""")
code(r"""
# (B, C) timings
tm = read_runs(PF / "timings.csv"); tm["N (M)"] = tm.N // 10**6
m = tm.groupby(["N (M)", "build", "fix", "variant"]).ms.mean().unstack("variant") / 1e3
m["streams gain"] = 1 - m.streams / m.nostreams
tbl = m.unstack(["build", "fix"])
nost = tbl["nostreams"][[("def", "orig"), ("seq", "orig"), ("nopf", "orig"), ("def", "fix"), ("seq", "fix"), ("nopf", "fix")]]
nost.columns = [f"{b} {f}" for b, f in nost.columns]
nost["paper no-streams"] = paper["GPU no-streams (s)"]
display(Markdown("**GPU time without streams (s)**")); display(nost.round(3))
gain = tbl["streams gain"][[("def", "orig"), ("seq", "orig"), ("nopf", "orig"), ("def", "fix"), ("seq", "fix"), ("nopf", "fix")]]
gain.columns = [f"{b} {f}" for b, f in gain.columns]
gain["paper"] = 1 - paper["GPU streams (s)"] / paper["GPU no-streams (s)"]
display(Markdown("**Streams gain (time saved by streams), per build**"))
display(gain.style.format(lambda v: "—" if pd.isna(v) else f"{v:+.1%}"))
""")
code(r"""
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.8))
base = nost["def fix"]
for colname, c, mk in [("seq orig", S4, "D"), ("nopf orig", S3, "s"), ("paper no-streams", S2, "o"),
                       ("seq fix", S4, "x"), ("nopf fix", S3, "+")]:
    v = (nost[colname] / base - 1) * 100; v = v.dropna()
    a.plot([NS.index(n) for n in v.index], v.values, color=c, marker=mk, lw=1.4 if "orig" in colname or "paper" in colname else 0,
           ls="-" if "fix" not in colname else "none", label=colname, ms=8)
a.axhline(0, color=INK2, lw=1); a.set_xticks(range(len(NS)), [f"{n}M" for n in NS])
a.set_ylabel("no-streams time vs def-fixed (%)"); a.set_title("Page migration explains the paper's slower no-streams"); a.legend(fontsize=8)
for colname, c in [("def fix", S1), ("seq fix", S4), ("nopf fix", S3)]:
    v = gain[colname].dropna() * 100
    b.plot([NS.index(n) for n in v.index], v.values, color=c, marker="o", label=colname)
v = gain["paper"].dropna() * 100
b.plot([NS.index(n) for n in v.index], v.values, color=S2, marker="o", ls="--", label="paper")
b.axhline(0, color=INK2, lw=1); b.set_xticks(range(len(NS)), [f"{n}M" for n in NS])
b.set_ylabel("streams gain (%)"); b.set_title("With migration removed, streams gain ≈ 0 everywhere"); b.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
md(r"""
**Results:**
- **Page faults.** Only `seq / orig` (75 fault events, 491 pages) and `nopf / orig` (74 events, 518 pages) page-fault on the GPU inside the timed solve. With the fix, every build has **zero**.
- **No-streams times.**
  - Without the fix, `seq` and `nopf` reproduce the paper's no-streams column: 2.095 / 2.093 s against 2.094 s at 8M, and 4.552 / 4.564 s against 4.543 s at 16M.
  - With the fix, all three builds collapse onto one value: 1.992 s at 8M and 4.373–4.376 s at 16M.
  - Without the fix, `nopf` costs 4 % at 64M (17.604 s against 16.921 s).
- **Default build.** The fix also makes the default build 4–13 ms faster at 1M–16M (for example 0.193 → 0.183 s at 1M). The original code's start-up prefetch is asynchronous and never synchronized, so part of the migration probably still falls inside the timer (not directly tested).
- **Streams gain.** In every build, fixed or not, the gain stays within ±1.5 %, except one 1M point at +3.8 %. That point is the `seq` build, which has 3 runs, and 3.8 % at 1M is about 7 ms, which can be run-to-run noise.

**Conclusion:** once page migration is kept out of the timed region, CUDA streams in this code give **no measurable benefit**. The paper's reported 4–17 % is the page-migration cost in its no-streams measurement, not kernel concurrency.
""")

# ------------------------------------------------------------------------------- §12
md(r"""
## 12. Table 8 and the one-time cuBLAS start-up cost

Table 8 of the paper breaks GPU time down using the code's NVTX ranges: init, memory, cuBLAS, SpMV and overall. We profiled 1M–10M with Nsight Systems (job 35355), then repeated the profile with `CUDA_MODULE_LOADING=EAGER` (job 35359) to test whether the paper's constant ~1.1 s offset is one-time library loading.
""")
code(r"""
t8 = pd.read_csv(RAW / "p3_table8.csv"); t8 = t8[t8.variant == "gpu_nostreams_s10"].set_index("N_M")
ea = pd.read_csv(RAW / "p3_eager_table8.csv"); ea["mode"] = ea.variant.str.split("_").str[-1]; ea = ea.set_index(["mode", "N_M"])
paper8 = pd.DataFrame({"cublas": [1.294, 1.362, 1.651, 2.057], "spmv": [0.074, 0.152, 0.376, 0.747],
                       "overall": [1.704, 1.797, 2.383, 3.336]}, index=[1, 2, 4, 8])
cmp8 = pd.DataFrame({
    "SpMV ours": t8.spmv.reindex(paper8.index), "SpMV paper": paper8.spmv,
    "cuBLAS lazy": ea.loc["LAZY"].cublas, "cuBLAS eager": ea.loc["EAGER"].cublas, "cuBLAS paper": paper8.cublas,
    "cublasCreate eager": ea.loc["EAGER"].cublas_first,
    "overall lazy": ea.loc["LAZY"].overall, "overall eager": ea.loc["EAGER"].overall, "overall paper": paper8.overall})
cmp8.index.name = "N (M)"; cmp8.round(3)
""")
md(r"""
- **SpMV:** within about 15 % of the paper.
- **cuBLAS and overall:** with CUDA 12's default *lazy* loading, `cublasCreate` costs about 20 ms and the paper's values are about 1.1 s higher. With *eager* loading, `cublasCreate` costs 0.8–1.1 s and the numbers approach Table 8. So Table 8 most likely includes one-time cuBLAS initialisation.
- **Not reproducible with the paper's generator:** the 6M (~760–890 iterations) and 10M (no convergence in 1000) rows of Table 8:
""")
code(r"""
iters = {}
for f in sorted((RAW / "p3_profiles").glob("gpu_nostreams_s10_*M.sqlite"), key=lambda p: int(re.findall(r"_(\d+)M", p.name)[0])):
    db = sqlite3.connect(f)
    n = db.execute("SELECT COUNT(*) FROM NVTX_EVENTS WHERE COALESCE(text,(SELECT value FROM StringIds WHERE id=textId)) = 'mat_vec_hepta_cuda'").fetchone()[0]
    iters[int(re.findall(r"_(\d+)M", f.name)[0])] = n // 2 - 1      # 2 SpMVs per iteration
pd.Series(iters, name="iterations (seed 10)").to_frame().T
""")

# ------------------------------------------------------------------------------- §13
md(r"""
## 13. Correctness findings

These do not change the paper's performance conclusions, but they matter for exact replication:
- **OpenMP data race:** the OpenMP SpMV scatters into `y[k]` with no atomic update. At 16M the OpenMP solution changes from run to run; with 1 thread it matches the sequential solver.
- **GPU atomics:** `atomicAdd` summation order makes the last digit of ‖x‖ vary at 16M, equally in both variants. Iteration counts never change.
- **Sanitizer:** `compute-sanitizer` (memcheck, racecheck, synccheck) reports 0 errors. racecheck only covers shared memory, so it cannot see the cross-stream races found in §10.
""")
code(r"""
cols = ["N", "threads", "seq_iter", "seq_err", "seq_ms", "omp_iter", "omp_err", "omp_ms", "check"]
det = read_runs(RAW / "p2_35348" / "determinism_omp.csv", names=cols)
det[["threads", "seq_err", "omp_err", "omp_iter", "check"]]
""")

# ------------------------------------------------------------------------------- §14
md(r"""
## 14. Where and why the exact results could not be replicated

| Where | Paper | Ours | Why | Evidence |
|---|---|---|---|---|
| GPU iterations, published code | 172 | 146 | GPU program never seeds `rand()`; the paper used seed 10 | established (§6) |
| CUDA streams gain | 4–17 % | ≈ 0 % | Paper's no-streams times include managed-memory page migration (75 GPU fault events per solve); stream overlap is capped at 1.8 % | established (§10–11: faults appear only in the slow builds, and the fix removes both the faults and the slowdown) |
| Streams time at 1M/2M | 0.168 / 0.357 s | 0.194 / 0.384 s (0.183 / 0.372 s with the prefetch fix) | partly the unsynchronized start-up prefetch; the remaining 4–9 % is not identified | unexplained |
| Table 8 cuBLAS/overall | ~1.1 s higher | — | one-time cuBLAS start-up counted (eager module loading) | strongly supported (§12) |
| Table 8 residual at 2–4M | — | 0.1–0.6 s lower | not identified | unexplained |
| Table 8, 6M and 10M rows | smooth | 760–890 iterations / not converged | the seed-10 matrix is ill-conditioned at these sizes | established (§12) |
| CPU time | — | ±2 % | GCC vs NVHPC `nvc`, OS and runtime | probable |
| OpenMP peak | 16 threads | 20 threads (+3 %) | compiler / OpenMP runtime / thread placement | probable |
| 32M, 64M; Figs 6–7 | plots/screenshots only | — | no numbers published | not checkable |

**Bottom line:**
- **Reproduced:** iterations, CPU times, OpenMP scaling, GPU speedups and the per-iteration bounds.
- **Not reproduced:** the CUDA-streams speedup. It disappears as soon as both variants are measured without page migration.

**For the term project:**
- The fair baseline is the prefetched GPU solver.
- Real concurrency first needs the device-wide syncs and host-blocking dot products removed.
- The 13 % GPU idle time at 1M (versus 1 % at 16M) is the opening for CUDA Graphs and kernel fusion.
""")


# ------------------------------------------------------------------------------- §15
md(r"""
## 15. Beyond reproduction: removing the serialization (Phase 5, steps 1–3)

§10 showed why streams cannot help in the published code. Every iteration stalls at seven points:
- a `cudaDeviceSynchronize()` after each of the 2 SpMVs;
- 5 `cublasDdot` calls that return their result to the host and block it.

`src/bicgstab_async.cu` removes these stalls step by step. The arithmetic stays identical (same kernels, same order, same SpMV), so any difference in time is purely a scheduling effect.

| Mode | Change | Host waits per iteration |
|---|---|---|
| `nostreams`, `streams` | The paper's two solvers, verbatim (references) | 7 |
| `events` (step 1) | No device sync after SpMV; cross-stream dependencies (and the 3 races) expressed with events | 5 |
| `async1` (step 2) | cuBLAS **device pointer mode**: dot results and the β/α/ω/err updates stay on the GPU (one-thread kernels); the host checks convergence every K iterations | 1/K |
| `async` (step 3) | As `async1`, on 3 streams with an explicit dependency graph | 1/K |

The heart of step 2. The dot product writes into GPU memory, and the scalar update runs on the GPU:
""")
code(r"""
src = (ROOT / "src" / "bicgstab_async.cu").read_text().splitlines()
start = next(i for i, l in enumerate(src) if "__global__ void k_beta" in l)
print("\n".join(src[start - 1:start + 9]))
print("   ...")
loop = next(i for i, l in enumerate(src) if "CB(cublasDdot(hM, n, w.r0, 1, w.r, 1, &c->rho));" in l)
print("\n".join(src[loop - 3:loop + 9]))
""")
md(r"""
**The job (`scripts/phase5_async.sbatch`, job 35538):**
1. Correctness at 1M–8M: every mode must give the paper's iteration counts.
2. compute-sanitizer (memcheck, synccheck).
3. nsys traces at 1M and 16M.
4. Timings at 1M–64M: 1 warm-up plus 5 runs.
""")
code(r"""
if RUN_ON_CLUSTER:
    node("sbatch --wait scripts/phase5_async.sbatch", time="00:05:00")
    pull()
P5 = RAW / "p5"
corr = read_runs(P5 / "correctness.csv", names=["N", "mode", "K", "iter", "err", "ms", "executed"])
corr["N (M)"] = corr.N // 10**6
display(Markdown("**1. Correctness: iterations / ‖x‖ per mode (K=1), and iterations executed with K=10**"))
display(corr[corr.K == 1].pivot(index="N (M)", columns="mode", values="iter").join(
        corr[corr.K == 1].pivot(index="N (M)", columns="mode", values="err")[["async"]].rename(columns={"async": "‖x‖ (all modes)"})))
display(corr[corr.K == 10].pivot(index="N (M)", columns="mode", values="executed").add_suffix(" executed (K=10)"))
log = (RAW / "phase5_35538.log").read_text()
print("compute-sanitizer:", sorted(set(re.findall(r"ERROR SUMMARY: \d+ errors", log))))
""")
code(r"""
def host_waits(path):
    db = sqlite3.connect(path)
    st_, rows = kernel_stats(path)
    t0 = rows[0][0]
    q = lambda pat: db.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id "
                               "WHERE s.value LIKE ? AND r.start >= ?", (pat, t0)).fetchone()[0]
    return {**{k: round(v, 2) for k, v in st_.items() if k != "cudaDeviceSynchronize (ms)"},
            "cudaDeviceSynchronize calls": q("cudaDeviceSynchronize%"), "cudaStreamSynchronize calls": q("cudaStreamSynchronize%")}
display(Markdown("**2. Nsight Systems: what each step removed**"))
pd.DataFrame({f"{m} {n}": host_waits(P5 / "nsys" / f"{m}_{n}.sqlite")
              for n in ["1M", "16M"] for m in ["streams", "events", "async1", "async"]}).T
""")
code(r"""
t5 = pd.read_csv(P5 / "timings.csv"); t5["N (M)"] = t5.N // 10**6
t5["config"] = t5["mode"] + t5["K"].map(lambda k: "" if k == 1 else f" K={k}")
m5 = t5.groupby(["N (M)", "config"]).ms.mean().unstack() / 1e3
rel = (m5.div(m5["nostreams"], axis=0) - 1)
order = ["streams", "events", "async1", "async", "async1 K=10", "async K=10"]
display(Markdown("**3. Time relative to the paper's no-streams solver (5 runs, prefetched data)**"))
display(rel[order].style.format("{:+.1%}").background_gradient(cmap="RdBu", vmin=-0.06, vmax=0.06, axis=None))
fig, ax = plt.subplots(figsize=(7, 3.6))
for c, color in [("streams", S2), ("events", S3), ("async1", S4), ("async", S1)]:
    ax.plot(range(len(NS)), rel[c] * 100, color=color, marker="o", label=c)
ax.axhline(0, color=INK2, lw=1); ax.set_xticks(range(len(NS)), [f"{n}M" for n in NS])
ax.set_ylabel("time vs paper no-streams (%)"); ax.set_title("Removing the serialization: ≤5% at 1M, ≈0 at 64M"); ax.legend(); plt.show()
""")
md(r"""
**What Phase 5 shows:**
- **The serialization is gone.**
  - Host syncs dropped from 351 device + 1728 stream syncs to about 1 stream sync per iteration.
  - GPU idle time at 1M fell from **14.3 % to 3.6 %**.
  - Iteration counts are unchanged in every mode (172, 197, …, 318).
- **The time saved is small: −5 % at 1M, −0.2 % at 64M.** Kernel execution was already 87 % of the published solver's time at 1M (154 ms of kernels in a 177 ms window) and 99 % at 16M, so idle time was never the main cost, and at large N it was negligible. Run-to-run variation reaches 3.5 % at 1M, so the 1M gain is only about 3 standard errors.
- **Streams add almost nothing.** `async` (3 streams) vs `async1` (1 stream) differs by only 0.1–1.2 points, even with correct dependencies. BiCGStab has too little independent work.
- **Checking convergence every 10 iterations (K=10) is worse than K=1.** The 7–9 extra iterations cost more than the host syncs saved.

**Implication for the proposal:** the remaining time is memory-bound kernel work. The next gains must come from **moving fewer bytes**: kernel fusion (estimated about 56 → 32 vector passes per iteration) and a gather-form SpMV without atomics. **CUDA Graphs** can remove the last ~4 % idle at small N.
""")


# ------------------------------------------------------------------------------- §16
md(r"""
## 16. Kernel fusion, atomic-free SpMV and CUDA Graphs (Phase 6)

§15 showed that the solver is bound by memory traffic, not by scheduling. Phase 6 (`src/bicgstab_fused.cu`) therefore reduces the **bytes moved per iteration**. Each iteration becomes 8 kernels:

| Kernel | Work | Replaces (paper tasks) |
|---|---|---|
| F1 | `p = r + β(p − ω·v)` | T6–T9 (4 cuBLAS calls) |
| F2 | `v += A·p` (gather) + partial `r0·v` | T10, T12 |
| R2 | α = ρ / Σ | T13, T15 |
| F3 | `s = r − α·v` | T14, T16 |
| F4 | `t += A·s` (gather) + partial `t·s`, `t·t` | T17, T19, T21 |
| R4 | ω = Σ(t·s) / Σ(t·t) | T22, T25 |
| F5 | `x += α·p + ω·s`, `r = s − ω·t` + partial `r0·r`, `x·x` | T23–T27, T30, next T3 |
| R5 | err, convergence, next ρ and β | T28–T32, T1, T4 |

**Three design choices:**
- **Gather-form SpMV.** Thread `k` owns `y[k]` and adds its 7 terms in the same order as the sequential CPU loop, with no atomics. It is deterministic, and the owning thread holds the final value, so the following dot product is fused into the same kernel.
- **Early exit.** Every kernel returns at once when the device flag `done` is set, so iterations launched past convergence change nothing.
- **Iteration counter in GPU memory.** All iterations are identical, so K of them can be captured once as a **CUDA Graph** and replayed.

The gather SpMV with its fused dot product:
""")
code(r"""
src = (ROOT / "src" / "bicgstab_fused.cu").read_text().splitlines()
a = next(i for i, l in enumerate(src) if "spmv_row(const double" in l)
print("\n".join(src[a - 2:a + 10])); print("   ...")
b = next(i for i, l in enumerate(src) if "__global__ void f2_spmv_dot" in l)
print("\n".join(src[b:b + 13]))
""")
code(r"""
if RUN_ON_CLUSTER:
    node("sbatch --wait scripts/phase6_fused.sbatch", time="00:05:00")
    pull()
P6 = RAW / "p6"
c6 = read_runs(P6 / "correctness.csv", names=["N", "mode", "K", "iter", "err", "ms", "extra"])
c6["config"] = c6["mode"] + c6["K"].map(lambda k: "" if k == 1 else f" K={k}"); c6["N (M)"] = c6.N // 10**6
display(Markdown("**Correctness: iterations and ‖x‖ for every configuration (nostreams = the paper's solver)**"))
display(c6.pivot(index="N (M)", columns="config", values="iter"))
display(c6.pivot(index="N (M)", columns="config", values="err").nunique(axis=1).rename("distinct ‖x‖ values across configs").to_frame().T)
log6 = (RAW / "phase6_35546.log").read_text()
print("compute-sanitizer:", sorted(set(re.findall(r"(ERROR SUMMARY: \d+ errors|RACECHECK SUMMARY: \d+ hazards)", log6))))
""")
code(r"""
t6 = pd.read_csv(P6 / "timings.csv"); t6["N (M)"] = t6.N // 10**6
t6["config"] = t6["mode"] + t6["K"].map(lambda k: "" if k == 1 else f" K={k}")
m6 = t6.groupby(["N (M)", "config"]).ms.mean().unstack() / 1e3
sp6 = (1 / m6.div(m6["nostreams"], axis=0))[["async", "fused", "fused K=10", "graph", "graph K=10", "graph K=50"]]
display(Markdown("**Speedup over the paper's GPU solver (5 runs each)**"))
display(sp6.style.format("{:.2f}×").background_gradient(cmap="Blues", axis=None))
fig, ax = plt.subplots(figsize=(7, 3.6))
for c_, color in [("async", S3), ("fused", S1), ("graph K=10", S2)]:
    ax.plot(range(len(NS)), sp6[c_], marker="o", color=color, label=c_)
ax.axhline(1, color=INK2, lw=1); ax.set_xticks(range(len(NS)), [f"{n}M" for n in NS]); ax.set_ylim(0.9, 1.85)
ax.set_ylabel("speedup vs paper"); ax.set_title("Fusion: 1.43–1.71× with identical iterations"); ax.legend(); plt.show()
""")
code(r"""
def group_time(path, groups):
    db = sqlite3.connect(path); nm = dict(db.execute("SELECT id, value FROM StringIds"))
    rows = [(a, b, nm[n]) for a, b, n in db.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")]
    t0 = next(a for a, b, n in rows if n.startswith(groups[0][1][0]))
    out = {g: 0.0 for g, _ in groups}
    for a, b, n in rows:
        if a >= t0:
            for g, px in groups:
                if any(n.startswith(x) for x in px): out[g] += (b - a) / 1e9; break
    return out
kt = pd.DataFrame({
    "paper (cuBLAS + atomic SpMV)": group_time(RAW / "p2_35348" / "nsys" / "gpu_nostreams_s10_16M.sqlite",
        [("SpMV (s)", ["mat_vec"]), ("vector ops (s)", ["axpy", "copy"]), ("reductions (s)", ["dot", "reduce"])]),
    "fused": group_time(P6 / "nsys" / "fused_K1_16M.sqlite",
        [("SpMV (s)", ["f2_", "f4_"]), ("vector ops (s)", ["f1_", "f3_", "f5_"]), ("reductions (s)", ["r2_", "r4_", "r5_"])])}).T
kt["total (s)"] = kt.sum(axis=1)
display(Markdown("**Kernel time at 16M by kind (nsys; the fused SpMV includes its fused dot products)**")); kt.round(2)
""")
md(r"""
**What Phase 6 shows:**
- **Correct and deterministic.** Every configuration converges in exactly the paper's iteration counts, with the **same ‖x‖ to 6 decimals** at every N from 1M to 64M. The fused reductions sum in a different order than cuBLAS, but the results agree. compute-sanitizer reports 0 errors, and racecheck reports 0 shared-memory hazards.
- **1.43–1.71× faster than the paper's GPU solver.** The speedup is largest at 1M, where launch overhead is a bigger share of the time; at large N it settles at 1.43×.
- **The savings come from the vector operations,** which fall from about 1.9 s to about 1.15 s at 16M; reductions nearly vanish. The gather SpMV (with its fused dot products) costs the same as the paper's atomic SpMV alone, so atomics were not the bottleneck on this GPU; streaming the 7 matrix diagonals is.
- **Close to the hardware limit.** At 16M, F1 moves 4 vectors (512 MB) in 0.875 ms, which is about 585 GB/s, or 91 % of the RTX A4500's 640 GB/s peak.
- **CUDA Graphs add ≤ 1 %.** After fusion the GPU is idle only 3 % of the time at 1M and 0.2 % at 16M, so little launch overhead remains to remove.

**For the adaptive controller (proposal):**
- Fusion should always be on: it never loses.
- Graphs help only at small N.
- Streams add nothing for this algorithm.

So an adaptive policy has little to choose between on this GPU. The remaining headroom is in algorithmic changes (e.g. a pipelined BiCGStab that merges reductions, or a better-conditioned test problem), and in other GPUs, where launch overhead and bandwidth differ.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(C), "cells")
