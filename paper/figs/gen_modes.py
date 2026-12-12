# Generates figs/modes_timeline.tex: schematic CPU/GPU timelines of the four execution modes.
KERN = [("P",.55,"vec"),("V",.75,"spmv"),("RA",.32,"red"),("S",.55,"vec"),
        ("T",.75,"spmv"),("RO",.32,"red"),("X",.65,"vec"),("RC",.32,"red")]
L, LAT, GL = .10, .30, .22      # launch call, host wake-up latency, graph launch call
ITERS, XMAX = 2, 10.6
out = []
def kern(x, y, w, name, cls, faded=False):
    out.append(rf"\draw[k{cls}{',opacity=.35' if faded else ''}] ({x:.3f},{y-.18:.3f}) rectangle ({x+w:.3f},{y+.18:.3f}) node[midway,kl]{{{name}}};")
def launch(x, y, w=L, lab=None):
    out.append(rf"\fill[black!75] ({x:.3f},{y-.13:.3f}) rectangle ({x+w:.3f},{y+.13:.3f});")
    if lab: out.append(rf"\node[ann,above] at ({x+w/2:.3f},{y+.12:.3f}) {{{lab}}};")
def wait(x0, x1, y):
    if x1 - x0 > 1e-3:
        out.append(rf"\draw[wt] ({x0:.3f},{y-.13:.3f}) rectangle ({x1:.3f},{y+.13:.3f});")
def gap_marks(g0, g1, y):
    if g1 - g0 > .05:
        out.append(rf"\draw[idle] ({g0:.3f},{y}) -- ({g1:.3f},{y});")

def row(y, title, sub, mode):
    yc, yg = y, y - .55
    out.append(rf"\node[rowt,anchor=east] at (-.55,{y-.27:.3f}) {{\textbf{{{title}}}\\[-1pt]{{\scriptsize {sub}}}}};")
    out.append(rf"\node[lane,anchor=east] at (-.02,{yc}) {{CPU}};")
    out.append(rf"\node[lane,anchor=east] at (-.02,{yg}) {{GPU}};")
    out.append(rf"\draw[axis] (0,{yg-.24}) -- ({XMAX},{yg-.24});")
    cpu, gpu = 0.0, 0.0
    if mode in ("host", "stream"):
        for it in range(ITERS + 1):
            for name, w, cls in KERN:
                if cpu > XMAX - .1: break
                launch(cpu, yc); ready = cpu + L; cpu = ready
                start = max(gpu, ready); gap_marks(gpu, start, yg)
                if start + w > XMAX: break
                kern(start, yg, w, name, cls); gpu = start + w
                if (mode == "host" and cls == "red") or (mode == "stream" and name == "RC"):
                    wait(cpu, gpu, yc); cpu = gpu + LAT
    elif mode == "graph":
        K = 2
        launch(cpu, yc, GL, r"launch graph ($K$ it.)")
        start = cpu + GL + .08; gap_marks(0, start, yg); gpu = start
        for it in range(K):
            for name, w, cls in KERN:
                kern(gpu, yg, w, name, cls); gpu += w
        out.append(rf"\draw[gbox] ({start-.04:.3f},{yg-.27:.3f}) rectangle ({gpu+.04:.3f},{yg+.27:.3f});")
        wait(cpu + GL, gpu, yc); cpu = gpu + LAT
        launch(cpu, yc, GL, r"next graph"); s2 = cpu + GL + .08; gap_marks(gpu, s2, yg); gpu = s2
        for name, w, cls in KERN:
            if gpu + w > XMAX: break
            kern(gpu, yg, w, name, cls); gpu += w
    elif mode == "while":
        launch(cpu, yc, GL, r"one launch for the whole solve")
        start = cpu + GL + .08; gap_marks(0, start, yg); gpu = start; it = 0
        while True:
            done = False
            for name, w, cls in KERN:
                if gpu + w > XMAX: done = True; break
                kern(gpu, yg, w, name, cls); gpu += w
            if done: break
            it += 1
        out.append(rf"\draw[gbox] ({start-.04:.3f},{yg-.27:.3f}) -- ({XMAX:.3f},{yg-.27:.3f}) ({start-.04:.3f},{yg-.27:.3f}) -- ({start-.04:.3f},{yg+.27:.3f}) -- ({XMAX:.3f},{yg+.27:.3f});")
        out.append(rf"\node[ann,anchor=west] at ({cpu+GL+.15:.3f},{yc}) {{CPU free until the GPU clears the WHILE condition}};")

rows = [("host", "host", r"3 host waits / iteration"),
        ("stream:1", "stream", r"1 host wait / iteration"),
        ("graph:$K$", "graph", r"1 launch + 1 wait / $K$ it."),
        ("while:$K$", "while", r"1 launch / solve")]
for i, (t, m, s) in enumerate(rows):
    row(-1.8 * i, t, s, m)
yb = -1.8 * 3 - 1.3
lg = [("kvec", "vector kernel (P, S, X)"), ("kspmv", "SpMV + partial sums (V, T)"),
      ("kred", "reduction / scalar update (RA, RO, RC)")]
x = 0
for st, lab in lg:
    out.append(rf"\draw[{st}] ({x},{yb-.12}) rectangle ({x+.35},{yb+.12}); \node[ann,anchor=west] at ({x+.4},{yb}) {{{lab}}};")
    x += {"kvec":2.55,"kspmv":3.1,"kred":3.75}[st]
out.append(rf"\fill[black!75] ({x},{yb-.12}) rectangle ({x+.1},{yb+.12}); \node[ann,anchor=west] at ({x+.15},{yb}) {{launch call}};"); x += 1.5
out.append(rf"\draw[wt] ({x},{yb-.12}) rectangle ({x+.35},{yb+.12}); \node[ann,anchor=west] at ({x+.4},{yb}) {{host waits}};"); x += 1.6
out.append(rf"\draw[idle] ({x},{yb}) -- ({x+.4},{yb}); \node[ann,anchor=west] at ({x+.45},{yb}) {{GPU idle}};")
out.append(rf"\draw[->,gray!60] (0,{-1.8*3-.55-.24}) -- ({XMAX+.3},{-1.8*3-.55-.24}) node[ann,right] {{time}};")

hdr = r"""\documentclass[tikz,border=2pt]{standalone}
\usepackage{amsmath}
\usetikzlibrary{patterns}
\begin{document}
\begin{tikzpicture}[x=1.45cm,y=1cm,font=\sffamily\footnotesize,
 kvec/.style={draw=blue!60!black,fill=blue!18},
 kspmv/.style={draw=orange!70!black,fill=orange!30},
 kred/.style={draw=green!45!black,fill=green!25},
 kl/.style={font=\sffamily\tiny},
 wt/.style={draw=gray!70,pattern=north east lines,pattern color=gray!70},
 idle/.style={red!70!black,line width=1.2pt,dash pattern=on 1.5pt off 1pt},
 gbox/.style={draw=violet!80!black,densely dashed,line width=.7pt},
 ann/.style={font=\sffamily\scriptsize,inner sep=1pt},
 lane/.style={font=\sffamily\scriptsize,gray!60!black},
 rowt/.style={align=right,font=\sffamily\footnotesize},
 axis/.style={gray!50}]
"""
open("modes_timeline.tex", "w").write(hdr + "\n".join(out) + "\n\\end{tikzpicture}\n\\end{document}\n")
