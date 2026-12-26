#!/usr/bin/env python3
"""Write numbers.tex: every number the paper quotes, as LaTeX macros, read from the experiments.

    python3 scripts/numbers.py                       # default: ../experiments/results/darwin-arm64
    python3 scripts/numbers.py --results PATH         # another machine's results folder

Re-run it after any new experiment run and recompile: the text never holds a hard-coded number.
It also writes the paper's figures as TikZ (figures/ablation.tex).
Standard library only. The generated numbers.tex is committed, so the CI build does not need the
experiments folder.
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT.parent / "experiments" / "results" / "darwin-arm64"

# macro stems of the ablation items (\Abl<stem>: one thread, ...Par: all threads; GPU items
# ...F: f32, ...Df: df64)
STEM = {
    "V0": "StripOrder", "V1": "CoordLists", "V2": "DFourMask", "O1": "Atoms", "O6": "RadialTable",
    "O7": "SquaredMag", "O8": "BoundsCheck", "O11": "IdwAcc", "O12": "IdwSoa", "O13": "SepMax",
    "O14": "CentreZero", "O17": "Lut", "O19": "SortNet", "O20": "FusedMmse", "O25a": "LinOffsets",
    "O25b": "IdwLanes", "O25c": "NetNine",
    "G3": "GpuPhasors", "G13": "GpuSepMax", "G16": "GpuCoarse", "G22a": "GpuPool", "G23a": "GpuAtoms",
    "G23b": "GpuIdw", "G23c": "GpuNetwork", "G24a": "GpuStrips", "G24b": "GpuBands",
}
# an item is drawn in figures/ablation.tex if removing it costs at least SHOW (geometric mean over
# the scenes, on any of its backends); the rest is only counted in the text
SHOW = 1.15
CPU_BE, GPU_BE = ("single", "par"), ("gpu_f32", "gpu_df64")


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sci(x, digits=1):
    """1.1e-09 -> 1.1\\times10^{-9} (math mode); 0.47 -> 0.47, 1.9 -> 1.9."""
    if 0.01 <= abs(x) < 100:
        return f"{x:.{digits + 1}g}"
    m, e = f"{x:.{digits}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def factor(x):
    """Speedup: 662.57 -> 663, 2.066 -> 2.07, 1.53 -> 1.53."""
    return f"{x:,.0f}" if x >= 100 else f"{x:.2f}" if x < 10 else f"{x:.1f}"


def duration(s):
    """Seconds -> '17 min 46 s', '276 ms', '6.3 ms'."""
    if s >= 60:
        m, r = divmod(round(s), 60)
        return f"{m}~min {r}~s"
    if s >= 1:
        return f"{s:.2f}~s"
    ms = s * 1e3
    return f"{ms:.0f}~ms" if ms >= 100 else f"{ms:.1f}~ms"


# row labels of figures/ablation.tex (LaTeX; $...$ breaks pgfplots tick labels: \ensuremath)
LABELS = {
    "L0": "Unoptimized Rust",
    "O17": "Noise LUT",
    "V0": "Strip walk order", "V1": "Coordinate lists, \\ensuremath{O(n^2)\\to O(n)}", "V2": "D4 mask storage",
    "O1": "Shared-point atoms", "O6": "Radial \\ensuremath{C_{ck}} table", "O7": "Squared magnitudes",
    "O8": "One bounds check per window", "O11": "IDW with 4 accumulators",
    "O12": "IDW accumulators in SoA layout", "O13": "Separable max map", "O14": "Centre weight \\ensuremath{T(0)=0}",
    "O19": "Sorting network", "O20": "Fused MMSE, shared phasors", "O25a": "Precomputed offsets",
    "O25b": "IDW lanes", "O25c": "25-comparator network",
    "G3": "Phasors on the device", "G13": "Separable max map", "G16": "Coarse map kept on the device",
    "G22a": "Buffer pool", "G23a": "Generated atom sums", "G23b": "Unrolled IDW", "G23c": "Generated revision network",
    "G24a": "Compiled MMSE strips", "G24b": "Pipelined bands",
}
COLOR = {"single": "257DE0", "par": "F47230", "gpu_f32": "8E44AD", "gpu_df64": "1E9E62", "cpu": "4D4D4D"}
LEGEND = {"single": "one thread", "par": "\\MachineThreads{} threads", "gpu_f32": "GPU f32", "gpu_df64": "GPU df64"}


def write_ablation_tikz(path, cpu_rows, gpu_rows, cost, prec, refs=(), xmax=2.85, big_max=1000,
                        panels=(("flat", "flat"), ("mountainous", "mountainous"))):
    """pgfplots axes sharing the rows: the CPU items on top, the GPU items below (each block largest
    cost first). One speed panel per terrain class (`panels`: (class, title)), side by side: per row
    two bars (one thread and all threads, or GPU f32 and df64) from no change to the geometric mean
    over the class's scenes, a whisker from its fastest to its slowest scene, and the mean printed.
    Each panel has two linear scales, so that the whiskers of both are readable: the rows past
    `xmax` (the LUT, hundreds) in a strip of their own on top, 0 to `big_max` with its ticks above;
    the others below, 1 to `xmax`.
    Right: precision cost on a log axis, the worst |dpsi| over all scenes of the item's own effect,
    a line from the floor to the value (one per GPU precision); bit-identical rows are labelled
    instead (log 0 does not exist), GPU f32 near-tie flips (a string) are written as text.
    cost[id][backend]["by"][class] = {gm, min, max}; prec[id][cpu|gpu_f32|gpu_df64] = max |dpsi|;
    refs = [(label, lo, hi)]: shaded bands behind the rows (one rounding in each arithmetic)."""
    big = [i for i in cpu_rows if max(c["gm"] for c in cost[i].values()) > xmax]
    small = [i for i in cpu_rows if i not in big]
    unit, gap = 0.47, 0.45  # cm per row; rows between the two scales
    order, ys, y = [], {}, 0.0  # bottom to top
    for block, space in ((gpu_rows, 0.0), (small, 0.4), (big, 0.1 + gap)):
        y += space if order else 0
        for i in reversed(block):
            y += 1
            ys[i] = y
            order.append(i)
    ymin, ymax = 0.45, max(ys.values()) + 0.55
    ysplit = max(ys[i] for i in small + gpu_rows) + 0.55  # top of the lower scale
    floor, top = 1e-17, 1e1
    sh = 2.5  # bar shift, pt: the first backend of a row above the centre, the second below
    bes = lambda i: CPU_BE if i in cpu_rows else GPU_BE

    def common(ids, lo, hi, side="bottom"):
        return [
            f"  scale only axis, height={unit * (hi - lo):.2f}cm, ymin={lo:g}, ymax={hi:g},",
            f"  ytick={{{','.join(f'{ys[i]:g}' for i in ids)}}}, ytick style={{draw=none}}, y axis line style={{draw=none}},",
            "  tick label style={font=\\footnotesize}, x tick label style={font=\\scriptsize}, label style={font=\\footnotesize}, title style={font=\\footnotesize, yshift=-1ex},",
            f"  axis x line*={side}, axis y line*=left, xmajorgrids, xminorgrids, grid style={{black!14}}, minor grid style={{black!6}},",
        ]

    L = [
        "% generated by scripts/numbers.py from tables/real_ablation_summary.json: do not edit",
        "".join(f"\\definecolor{{abl{k.replace('_', '')}}}{{HTML}}{{{v}}}" for k, v in COLOR.items()),
        "\\begin{tikzpicture}",
    ]
    for p, (cl, title) in enumerate(panels):
        for part, ids in (("low", [i for i in order if i not in big]), ("big", [i for i in order if i in big])):
            if not ids:
                continue
            low = part == "low"
            name = f"p{p}" if low else f"b{p}"
            if not low:
                place = f"name={name}, at={{(p{p}.north west)}}, anchor=south west, yshift={unit * gap:.3f}cm"
            elif p == 0:
                place = f"name={name}"
            else:
                place = f"name={name}, at={{(p{p - 1}.south east)}}, anchor=south west, xshift=0.42cm"
            labels = ",".join("{" + LABELS[i] + " \\textbf{" + i + "}}" for i in ids) if p == 0 else ""
            L += [
                f"\\begin{{axis}}[{place}, width=0.215\\textwidth,",
                *(common(ids, ymin, ysplit) if low else common(ids, ysplit + gap, ymax, "top")),
                "  xbar, bar width=4.4pt, clip mode=individual,",
                f"  yticklabels={{{labels}}},",
                "  error bars/error bar style={black, line width=0.5pt}, error bars/error mark options={rotate=90, mark size=1.5pt, black, line width=0.5pt},",
            ]
            if low:
                L += [f"  xmin=1, xmax={xmax}, xtick={{1,1.5,2,2.5}}, minor xtick={{1.1,1.2,...,{xmax}}},",
                      "  xlabel={$t_\\mathrm{without}/t_\\mathrm{final}$},"]
            else:
                L += [f"  xmin=0, xmax={big_max}, xtick={{0,250,...,{big_max}}}, xticklabels={{0,250,500,750,}}, minor xtick={{50,100,...,{big_max}}},",
                      f"  title={{{title}}}, title style={{yshift=2ex}},"]
            if p == 0 and low:  # one legend, centred over the speed panels
                ly = 1 + (gap + ymax - ysplit - gap + 1.95) / (ysplit - ymin)
                L += [f"  legend style={{font=\\scriptsize, draw=none, fill=none, at={{(1.04,{ly:.3f})}}, anchor=south, /tikz/every even column/.append style={{column sep=5pt}}}},",
                      "  legend cell align=left, legend columns=4, area legend,"]
            L.append("]")
            x0 = 1 if low else 0
            for be in CPU_BE + GPU_BE:
                pts = []
                for i in ids:
                    c = cost[i].get(be, {}).get("by", {}).get(cl)
                    if be not in bes(i) or c is None:
                        continue
                    hi, lo = c["max"] - c["gm"], c["gm"] - max(c["min"], x0)
                    pts.append(f"({c['gm']:.4f},{ys[i]:g}) += ({max(hi, 0):.4f},0) -= ({max(lo, 0):.4f},0)")
                shift = sh if be in ("single", "gpu_f32") else -sh
                if pts:
                    L.append(f"\\addplot[fill=abl{be.replace('_', '')}, draw=none, bar shift={shift}pt, error bars/.cd, x dir=both, x explicit] "
                             f"coordinates {{{' '.join(pts)}}};")
                    if p == 0 and low:
                        L.append(f"\\addlegendentry{{{LEGEND[be]}}}")
            for i in ids:
                for be in bes(i):
                    c = cost[i].get(be, {}).get("by", {}).get(cl)
                    if c is None:
                        continue
                    dy = sh if be in ("single", "gpu_f32") else -sh
                    x, anchor, col = (c["max"], "west", "black!80") if low else (c["min"], "east", "white")
                    L.append(f"\\node[anchor={anchor}, font=\\fontsize{{5}}{{5}}\\selectfont, text={col}, inner xsep=2pt, inner ysep=0pt, yshift={dy}pt] "
                             f"at (axis cs:{x:.4f},{ys[i]:g}) {{{factor(c['gm'])}}};")
            if low and small and gpu_rows:
                y = (ys[small[-1]] + ys[gpu_rows[0]]) / 2
                L.append(f"\\draw[black!35, dashed] (axis cs:1,{y:g}) -- (axis cs:{xmax},{y:g});")
            L.append("\\end{axis}")
            if low and big:  # the same division between the two scales, in the middle of the gap
                L.append(f"\\draw[black!35, dashed] ([yshift={unit * gap / 2:.3f}cm]{name}.north west) -- ([yshift={unit * gap / 2:.3f}cm]{name}.north east);")
    L += [
        f"\\begin{{axis}}[at={{(p{len(panels) - 1}.south east)}}, anchor=south west, xshift=0.45cm, width=0.15\\textwidth,",
        *common(order, ymin, ymax),
        "  yticklabels={}, xmode=log, clip=false,",
        f"  xmin={floor:g}, xmax={top:g}, xtick={{1e-15,1e-10,1e-5,1}}, xticklabels={{$10^{{-15}}$,,$10^{{-5}}$,}}, minor xtick={{{','.join(f'1e{e}' for e in range(-17, 1))}}},",
        "  xlabel={precision: max $|\\Delta\\psi|$ (rad)},",
        "]",
    ]
    for lab, lo, hi in refs:  # reference bands first, so the rows are drawn on top
        L.append(f"\\fill[black!9] (axis cs:{lo:.3e},{ymin}) rectangle (axis cs:{hi:.3e},{ymax});")
        L.append(f"\\node[anchor=south, font=\\tiny, text=black!60, inner sep=1pt] at (axis cs:{(lo * hi) ** 0.5:.3e},{ymax}) {{{lab}}};")
    for i in order:
        if i == "L0":  # not one optimization: no precision cost of its own
            L.append(f"\\node[anchor=west, font=\\scriptsize, text=black!60, inner xsep=1pt] at (axis cs:{floor * 1.5:g},{ys[i]:g}) {{--}};")
            continue
        keys = [("cpu", 0.0)] if i in cpu_rows else [("gpu_f32", sh), ("gpu_df64", -sh)]
        if all(not prec.get(i, {}).get(k) for k, _ in keys):
            L.append(f"\\node[anchor=west, font=\\scriptsize, text=black!60, inner xsep=1pt] at (axis cs:{floor * 1.5:g},{ys[i]:g}) {{bit-identical}};")
            continue
        for k, dy in keys:
            v = prec.get(i, {}).get(k)
            col = f"abl{k.replace('_', '')}"
            if not v:
                L.append(f"\\node[anchor=west, font=\\tiny, text=black!60, inner sep=0pt, yshift={dy}pt] at (axis cs:{floor * 1.5:g},{ys[i]:g}) {{bit-identical}};")
                continue
            if isinstance(v, str):  # near-tie flips: net centres off the reference
                L.append(f"\\node[anchor=west, font=\\tiny, text={col}, inner sep=0pt, yshift={dy}pt] at (axis cs:{floor * 1.5:g},{ys[i]:g}) {{{v.replace('-', '$-$')} off df64}};")
                continue
            L.append(f"\\draw[{col}, line width=1pt, yshift={dy}pt] (axis cs:{floor:g},{ys[i]:g}) -- (axis cs:{v:.3e},{ys[i]:g});")
            L.append(f"\\fill[{col}, yshift={dy}pt] (axis cs:{v:.3e},{ys[i]:g}) circle[radius=1.6pt];")
            L.append(f"\\node[anchor=west, font=\\tiny, inner xsep=2pt, yshift={dy}pt] at (axis cs:{v:.3e},{ys[i]:g}) {{${sci(v)}$}};")
    L += ["\\end{axis}", "\\end{tikzpicture}", ""]
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(L))


STAGES = [("phase", "Phase and phasors"), ("revise", "Centre-phase revision"), ("coarse", "Coarse window, 4 directions"),
          ("idw", "IDW refinement"), ("select", "Final window and coherence"),
          ("noise", "Noise statistics \\ensuremath{\\psi_\\xi,\\sigma_v^2}"), ("mmse", "MMSE estimate"),
          ("total", "\\textbf{Whole filter}")]


def geomean(v):
    v = list(v)
    return math.exp(sum(map(math.log, v)) / len(v))


def median(v):
    v = sorted(v)  # `statistics` cannot load: this file shadows the standard module `numbers`
    return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2


def stage_times(path, lut_path, size="256"):
    """ns per output pixel of each stage, one thread, of unoptimized Rust (ladder `L0`), of the same
    with the LUT alone (`L0_LUT`, from `lut_path`) and of the final version:
    stage -> {"L0" | "L0_LUT" | "final": {scene: median of the warm runs}} (the terrain benchmark)."""
    runs = {}
    for r in [r for r in rows(path) if r["id"] in ("L0", "final")] + [r for r in rows(lut_path) if r["id"] == "L0_LUT"]:
        if r["rep"] != "cold" and r["size"] == size and r["backend"] == "single":
            for st, _ in STAGES:
                runs.setdefault((st, r["id"], r["input"]), []).append(float(r[st]) / float(r["centres"]) * 1e9)
    out = {st: {"L0": {}, "L0_LUT": {}, "final": {}} for st, _ in STAGES}
    for (st, v, scene), x in runs.items():
        out[st][v][scene] = median(x)
    return out


def write_stages_tikz(path, times):
    """Dumbbell plot, one row per stage in the filter's order, the whole filter last: time per pixel on
    a log axis (dots carry no length, so no zero is needed) of unoptimized Rust, of the same with
    the LUT alone (a ring, since it coincides with one of the others in most rows) and of the
    final version; geometric means over the scenes, thin lines from the fastest to the slowest
    scene, and the final version's speedup over the other two (= geometric mean over the scenes)."""
    n, lo, hi = len(STAGES), 10, 1e6
    y = {st: n - k + (0.4 if st != "total" else 0) for k, (st, _) in enumerate(STAGES)}
    ymin, ymax = 0.45, n + 0.95
    L = [
        "% generated by scripts/numbers.py from cpu_terrain.csv: do not edit",
        f"\\definecolor{{stgL0}}{{HTML}}{{8A8A8A}}\\definecolor{{stgLUT}}{{HTML}}{{{COLOR['single']}}}\\definecolor{{stgfinal}}{{HTML}}{{F0509F}}",
        "\\begin{tikzpicture}",
        "\\begin{axis}[width=0.47\\textwidth, scale only axis, height=%.2fcm, ymin=%g, ymax=%g, clip=false," % (0.42 * (ymax - ymin), ymin, ymax),
        f"  xmode=log, xmin={lo}, xmax={hi:g}, xtick={{1e1,1e2,1e3,1e4,1e5,1e6}}, xticklabels={{10~ns,100~ns,1~\\ensuremath{{\\mu}}s,10~\\ensuremath{{\\mu}}s,100~\\ensuremath{{\\mu}}s,1~ms}},",
        f"  minor xtick={{{','.join(f'{m}e{e}' for e in range(1, 6) for m in range(2, 10))}}},",
        f"  ytick={{{','.join(f'{y[st]:g}' for st, _ in reversed(STAGES))}}}, yticklabels={{{','.join('{' + lab + '}' for _, lab in reversed(STAGES))}}},",
        "  ytick style={draw=none}, y axis line style={draw=none}, axis x line*=bottom, axis y line*=left,",
        "  xmajorgrids, xminorgrids, grid style={black!14}, minor grid style={black!6},",
        "  tick label style={font=\\footnotesize}, x tick label style={font=\\scriptsize}, label style={font=\\footnotesize},",
        "  xlabel={time per pixel, one thread},",
        "]",
    ]
    for st, _ in STAGES:
        g = {v: geomean(times[st][v].values()) for v in ("L0", "L0_LUT", "final")}
        L.append(f"\\draw[black!30, line width=2pt] (axis cs:{g['final']:.3f},{y[st]:g}) -- (axis cs:{g['L0']:.3f},{y[st]:g});")
        for v in ("L0", "final"):
            x = times[st][v].values()
            L.append(f"\\draw[black, line width=0.5pt, |-|] (axis cs:{min(x):.3f},{y[st]:g}) -- (axis cs:{max(x):.3f},{y[st]:g});")
            L.append(f"\\fill[stg{v.replace('L0_LUT', 'LUT')}] (axis cs:{g[v]:.3f},{y[st]:g}) circle[radius=2.4pt];")
        L.append(f"\\draw[stgLUT, line width=1pt] (axis cs:{g['L0_LUT']:.3f},{y[st]:g}) circle[radius=3.7pt];")
        bold = "\\bfseries" if st == "total" else ""
        for v, dx in (("L0", 1.15), ("L0_LUT", 2.4)):
            L.append(f"\\node[anchor=east, font=\\footnotesize{bold}, inner sep=0pt, xshift={dx}cm] at (axis cs:{hi:g},{y[st]:g}) {{{factor(g[v] / g['final'])}$\\times$}};")
    L += [
        f"\\draw[black!35, dashed] (axis cs:{lo},1.7) -- (axis cs:{hi:g},1.7);",
        f"\\node[anchor=south, font=\\scriptsize, inner ysep=1pt, xshift=1.75cm, yshift=8pt] at (axis cs:{hi:g},{ymax}) {{speedup over}};",
        f"\\fill[stgL0, xshift=0.9cm, yshift=5pt] (axis cs:{hi:g},{ymax}) circle[radius=2.4pt];",
        f"\\draw[stgLUT, line width=1pt, xshift=2.1cm, yshift=5pt] (axis cs:{hi:g},{ymax}) circle[radius=2.9pt];",
        f"\\node[anchor=south, font=\\scriptsize, inner ysep=3pt, xshift=-0.6cm, yshift=4pt] at (axis cs:{(lo * hi) ** 0.5:g},{ymax}) "
        "{\\textcolor{stgL0}{\\large$\\bullet$}~unoptimized (L0)\\quad"
        "\\textcolor{stgLUT}{\\large$\\boldsymbol{\\circ}$}~unoptimized with the LUT (L0 + LUT)\\quad"
        "\\textcolor{stgfinal}{\\large$\\bullet$}~fully optimized};",
        "\\end{axis}", "\\end{tikzpicture}", "",
    ]
    path.write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=ROOT / "numbers.tex")
    a = ap.parse_args()
    res = a.results
    out = {}  # macro name -> (value, comment)

    def put(name, value, note):
        out[name] = (value, note)

    # --- leave-one-out ablation on real Sentinel-1 scenes (experiments: ./run_all.sh real_ablation;
    # analysis/real_ablation.py): cost = t(without)/t(final) per scene, geometric mean over the
    # scenes, as many flat as mountainous; the LUT (O17) comes from the terrain benchmark (256²,
    # one thread) until step_real_ablation_lut runs ---
    ra = json.loads((res / "tables" / "real_ablation_summary.json").read_text())
    items = ra["items"]
    put("RealSize", f"{ra['size']}^2", "crop size of the real-data ablation (math mode)")
    put("RealScenes", str(sum(ra["counts"].values())), "scenes of the real-data ablation")
    put("RealFlat", str(ra["counts"]["flat"]), "flat scenes (mean slope < 3 deg)")
    put("RealMountain", str(ra["counts"]["mountainous"]), "mountainous scenes (> 10 deg)")
    # time of the final GPU filter on those scenes: mean over the scenes of each one's warm median
    warm = {}
    for r in rows(res / "gpu_real_ablation.csv"):
        if r["id"] == "final" and r["rep"] != "cold" and r["input"] in ra["sites"] and r["size"] == str(ra["size"]):
            warm.setdefault((r["backend"], r["input"]), []).append(float(r["total"]))
    for be, name in (("gpu_df64", "RealGpuTime"), ("gpu_f32", "RealGpuTimeF")):
        t = [median(v) for (b, _), v in warm.items() if b == be]
        assert len(t) == sum(ra["counts"].values()), (be, len(t))
        ms = sum(t) / len(t) * 1e3
        put(name, f"{ms:.0f}~ms", f"final filter, {be}, mean of {len(t)} scenes (min {min(t) * 1e3:.1f}, max {max(t) * 1e3:.1f} ms)")
    put("RealMpx", f"{ra['size'] ** 2 / 1e6:.1f}", "crop of the real-data ablation, Mpx")
    cost, prec = {}, {}
    for i, d in items.items():
        cost[i] = {be: {"gm": c["all"]["gm"], "min": c["all"]["min"], "max": c["all"]["max"],
                        "by": {cl: {k: c[cl][k] for k in ("gm", "min", "max")} for cl in ("flat", "mountainous") if cl in c}}
                   for be, c in d["cost"].items()}
        # f32 near-tie flips are not a rounding error: their cost is the net count of centres the
        # optimization puts more than 1e-3 rad off the df64 reference (a string: drawn as text)
        prec[i] = {k: (0.0 if p["bit_identical"] else
                       f"{-p['off_ref_net']:+,} centres" if p["over_1e-3"] and "off_ref_net" in p else p["max_abs"])
                   for k, p in d["precision"].items()}
    # the LUT (O17) and plain Rust (L0: every optimization removed) integrate per pixel, minutes per
    # run at 2048^2: both come from the terrain benchmark, its scenes, 256^2, one and all threads
    put("LutOneThreadFromTerrain", "1", "1: the LUT cost is the terrain benchmark's (256^2)")
    terrain = {r["site"]: r["terrain"] for r in rows(res / "tables" / "terrain.csv")}
    runs = {}
    for f in ("cpu_terrain.csv", "cpu_terrain_par.csv"):
        for r in rows(res / f):
            if r["id"] in ("L0", "O17", "final") and r["rep"] != "cold" and r["size"] == "256":
                runs.setdefault((r["id"], r["backend"], r["input"]), []).append(float(r["total"]))
    med = {k: median(v) for k, v in runs.items()}
    summ = lambda v: {"gm": geomean(v), "min": min(v), "max": max(v)}
    for i in ("L0", "O17"):
        cost[i] = {}
        for be in CPU_BE:
            x = {k: med[i, be, k] / med["final", be, k] for k in terrain}
            cost[i][be] = summ(x.values()) | {"by": {cl: summ([v for k, v in x.items() if terrain[k] == cl])
                                                    for cl in ("flat", "mountainous")}}
    for be, suf in (("single", ""), ("par", "Par")):
        put(f"AblPlain{suf}", factor(cost["L0"][be]["gm"]), f"plain Rust over the final filter, geometric mean, {be}")
        put(f"AblPlain{suf}Min", factor(cost["L0"][be]["min"]), f"the same, smallest scene, {be}")
        put(f"AblPlain{suf}Max", factor(cost["L0"][be]["max"]), f"the same, largest scene, {be}")
    cpu_ids = [i for i in ra["rank_cpu"] if i in cost] + (["O17"] if "O17" not in ra["rank_cpu"] else [])
    gpu_ids = [i for i in ra["rank_gpu"] if i in cost]
    put("NumOpts", str(len(cpu_ids)), "CPU optimizations in the ablation")
    put("NumOptsGpu", str(len(gpu_ids)), "GPU optimizations in the ablation")
    for i in cpu_ids + gpu_ids:
        for be, suf in [("single", ""), ("par", "Par"), ("gpu_f32", "F"), ("gpu_df64", "Df")]:
            c = cost[i].get(be)
            if c:
                put(f"Abl{STEM[i]}{suf}", factor(c["gm"]), f"{i} geometric-mean cost, {be}")
                if c.get("min") is not None:
                    put(f"Abl{STEM[i]}{suf}Min", factor(c["min"]), f"{i} smallest scene cost, {be}")
                    put(f"Abl{STEM[i]}{suf}Max", factor(c["max"]), f"{i} largest scene cost, {be}")
    best = lambda i: max(c["gm"] for c in cost[i].values())
    lowest = lambda i: min(c["gm"] for c in cost[i].values())
    cpu_show = sorted([i for i in cpu_ids if best(i) >= SHOW], key=lambda i: -cost[i]["single"]["gm"])
    gpu_show = sorted([i for i in gpu_ids if best(i) >= SHOW], key=lambda i: -best(i))
    slower = [i for i in gpu_ids + cpu_ids if lowest(i) <= 1 / SHOW]  # the final filter is slower with it
    put("AblShown", f"{(SHOW - 1) * 100:.0f}", "an optimization is drawn if removing it costs >= this %")
    for tag, ids, bes in [("", cpu_ids, ("single",)), ("Par", cpu_ids, ("par",)), ("Gpu", gpu_ids, GPU_BE)]:
        rest = [i for i in ids if i not in cpu_show + gpu_show + slower]
        put(f"AblNumNeutral{tag}", str(len(rest)), f"items not drawn, {'/'.join(bes)}")
        put(f"RestBand{tag}", f"{max(abs(cost[i][b]['gm'] - 1) for i in rest for b in bes if b in cost[i]) * 100:.0f}",
            f"max |gm - 1| of the items not drawn, {'/'.join(bes)}, in %")
    rest = [i for i in cpu_ids if i not in cpu_show + slower]
    put("RestBandCpu", f"{max(abs(cost[i][b]['gm'] - 1) for i in rest for b in CPU_BE if b in cost[i]) * 100:.0f}",
        "max |gm - 1| of the CPU items not drawn, one thread and all threads, in %")
    put("AblNumSlower", str(len(slower)), "items the final filter is slower with (gm <= 1/SHOW)")

    # --- accuracy: each rung against the previous, worst over the equivalence inputs ---
    worst = {}
    for f in sorted(res.glob("equivalence_*.csv")):
        for r in rows(f):
            if r["kind"] != "ladder":
                continue
            v, ident = float(r["max_abs"]), r["bit_identical"] == "true"
            w = worst.get(r["id"], (0.0, True))
            worst[r["id"]] = (max(w[0], v), w[1] and ident)
    ident = sum(1 for v in worst.values() if v[1])
    put("NumBitIdentical", str(ident), "rungs bit-identical to the previous one")
    rounding = max(v[0] for i, v in worst.items() if i != "O17")
    put("RoundingErr", sci(rounding), "worst non-LUT difference, rad (summation order)")
    # O17 vs per-pixel integration: the ladder inputs and, once measured, the real 2048² scenes
    lut_err = max(worst["O17"][0], prec.get("O17", {}).get("cpu", 0.0))
    put("LutErr", sci(lut_err), "O17 vs per-pixel integration, worst over the synthetic, Swiss and real inputs, rad")

    # --- precision cost per optimization: its own effect (`own` rows: the ablation against the
    # same configuration with the item back on), worst over the scenes ---
    cpu_err = {i: prec[i].get("cpu", 0.0) for i in cpu_ids if i != "O17" and "cpu" in prec.get(i, {})}
    put("AblNumIdentical", str(sum(1 for v in cpu_err.values() if v == 0)), "CPU ablation variants bit-identical")
    rnd = [v for v in cpu_err.values() if v > 0]
    put("AblNumRounding", str(len(rnd)), "CPU ablation variants differing only by rounding (not O17)")
    put("AblRoundingErr", sci(max(rnd)), "worst of those, rad")
    put("CpuMaxErr", sci(max(rnd + [lut_err, rounding])), "worst CPU difference of any optimization, LUT included, rad")
    for be, suf in [("gpu_f32", "F"), ("gpu_df64", "Df")]:
        v = {i: items[i]["precision"][be] for i in gpu_ids if be in items[i]["precision"]}
        put(f"AblGpuNumIdentical{suf}", str(sum(1 for p in v.values() if p["bit_identical"])), f"GPU switches bit-identical, {be}")
        flips = {i: p for i, p in v.items() if p["over_1e-3"]}
        for i, p in flips.items():
            put(f"Abl{STEM[i]}{suf}Err", sci(p["max_abs"]), f"{i} worst |dpsi| over the scenes, {be}, rad")
            put(f"Abl{STEM[i]}{suf}Flips", f"{p['over_1e-3']:,}", f"{i}: centres moved by more than 1e-3 rad, all scenes, {be}")
            if "off_ref_net" in p:
                put(f"Abl{STEM[i]}{suf}OffRef", f"{-p['off_ref_net']:,}".replace("-", "$-$"),
                    f"{i}: centres more than 1e-3 rad off df64 the optimization adds, all scenes, {be}")
        o = ra.get("gpu_off_ref", {}).get(be)
        if o and o["centres"] is not None:
            put(f"GpuOffRef{suf}", f"{o['centres']:,}", f"final {be}: centres more than 1e-3 rad off the df64 final, all scenes")
            put(f"GpuOffRef{suf}Pct", f"{100 * o['centres'] / o['of']:.2f}", f"the same, % of {o['of']:,} centres")
        rest = [p["max_abs"] for i, p in v.items() if not p["over_1e-3"] and not p["bit_identical"]]
        if rest:
            put(f"AblGpuRoundingErr{suf}", sci(max(rest)), f"worst rounding-only GPU switch, {be}, rad")

    # --- figures/ablation.tex: the optimizations that cost >= SHOW, CPU and GPU, with their
    # precision cost; reference bands: one rounding of a phase 1 <= |psi| <= pi in each arithmetic,
    # eps/2 .. eps (half an ulp of |psi|; eps = machine epsilon), on any device ---
    refs = [(lab, eps / 2, eps) for lab, eps in [("f64", 2.0**-52), ("f32", 2.0**-23)]]
    prec.setdefault("O17", {})["cpu"] = lut_err
    write_ablation_tikz(ROOT / "figures" / "ablation.tex", ["L0"] + cpu_show, gpu_show, cost, prec, refs,
                        panels=(("flat", "flat (\\RealFlat{} scenes)"), ("mountainous", "mountainous (\\RealMountain{} scenes)")))
    # --- figures/stages.tex: every stage, plain Rust against the final version (one thread, 256²) ---
    times = stage_times(res / "cpu_terrain.csv", res / "cpu_terrain_l0lut.csv")
    write_stages_tikz(ROOT / "figures" / "stages.tex", times)
    g = {st: {v: geomean(x.values()) for v, x in d.items()} for st, d in times.items()}
    put("StageScenes", str(len(times["total"]["L0"])), "scenes of the per-stage comparison")
    put("StageNoiseShare", f"{100 * geomean(times['noise']['L0'][k] / t for k, t in times['total']['L0'].items()):.1f}", "noise statistics, % of unoptimized Rust's time")
    put("StageNoiseX", factor(g["noise"]["L0"] / g["noise"]["final"]), "speedup of the noise statistics")
    rest = [g[st]["L0"] / g[st]["final"] for st, _ in STAGES if st not in ("noise", "total", "phase")]
    put("StageRestMin", factor(min(rest)), "smallest speedup of the other optimized stages")
    put("StageRestMax", factor(max(rest)), "largest speedup of the other optimized stages")
    put("StageTotalX", factor(g["total"]["L0"] / g["total"]["final"]), "speedup of the whole filter, one thread")
    put("StageLutAloneX", factor(g["total"]["L0"] / g["total"]["L0_LUT"]), "what the LUT alone gives unoptimized Rust, one thread")
    put("StageOthersX", factor(g["total"]["L0_LUT"] / g["total"]["final"]), "what the other optimizations give on top of the LUT, one thread")
    put("StageIdwShare", f"{100 * g['idw']['final'] / g['total']['final']:.0f}", "IDW refinement (the slowest stage left), % of the final time")
    assert max((st for st, _ in STAGES if st != "total"), key=lambda st: g[st]["final"]) == "idw"
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "tables" / "real_ablation.tex").write_text((res / "tables" / "real_ablation.tex").read_text())

    # --- reverse experiment: the R job on every backend ---
    rev = {r["backend"]: r for r in rows(res / "reverse" / "reverse.csv")}

    def t(prefix):
        k = next(k for k in rev if k.startswith(prefix))
        return float(rev[k]["warm"])

    r0 = t("R0")
    size = re.search(r"(\d+)²", (res / "reverse" / "reverse.md").read_text()).group(1)
    put("CropSize", f"{size}\\times{size}", "reverse-experiment crop (math mode)")
    put("TimeR", duration(r0), "R0, one thread")
    mins = round(r0 / 60)
    art = "an" if str(mins).startswith("8") or mins in (11, 18) or 80 <= mins < 90 else "a"
    put("TimeRMinutes", f"{art} {mins}-minute", "R0 rounded, with its article ('an 18-minute job')")
    # multi-thread WebAssembly run: its label carries the machine's thread count ("…, 11 threads")
    wasm_mt = next(k for k in rev if re.fullmatch(r"WebAssembly CPU \(Firefox\), \d+ threads", k))
    put("WasmThreads", re.search(r"(\d+) threads", wasm_mt).group(1), "threads of the WebAssembly CPU run")
    for name, prefix in [("TimeOneThread", "Rust, native, 1 thread"),
                         ("TimeRayon", "Rust, native, rayon"),
                         ("TimeGpuFThirtyTwo", "Rust, native GPU (Metal) f32, current, phase only"),
                         ("TimeGpuDf", "Rust, native GPU (Metal) df64 (default)"),
                         ("TimeWebGpu", "WebGPU (Deno) f32, phase only"),
                         ("TimeWasmThreads", wasm_mt)]:
        s = t(prefix)
        put(name, duration(s), prefix)
        put(name.replace("Time", "Speedup"), factor(r0 / s), f"R0 / {prefix}")

    # --- the same crop against the direct Rust baseline (L0: per-pixel integration, no optimizations) ---
    l0 = t("Rust L0")
    put("TimeLZero", duration(l0), "Rust L0, one thread, reverse crop")
    for name, prefix in [("OneThread", "Rust, native, 1 thread"),
                         ("Rayon", "Rust, native, rayon"),
                         ("GpuDf", "Rust, native GPU (Metal) df64 (default)"),
                         ("GpuFThirtyTwo", "Rust, native GPU (Metal) f32, current, phase only")]:
        put(f"SpeedupLZero{name}", factor(l0 / t(prefix)), f"Rust L0 / {prefix}")

    # --- R reference vs the final (LUT) Rust filter, on the reverse crop ---
    ag = rows(next((res / "reverse").glob("r_agreement_R0_*.csv")))
    put("RAgreement", sci(float(next(r for r in ag if r["ref"] == "rust_final")["max_abs"])),
        "R0 vs final Rust filter, rad")

    # --- backends relative to one thread (same reverse crop) ---
    one = t("Rust, native, 1 thread")
    put("RayonOverOne", f"{one / t('Rust, native, rayon'):.1f}", "one thread / rayon")
    put("GpuDfOverOne", f"{one / t('Rust, native GPU (Metal) df64 (default)'):.0f}", "one thread / GPU df64")

    # --- GPU history: the strip change (G4) on synthetic vs real data, full filter ---
    gh = {(r["rung"], r["input"]): float(r["warm"]) for r in rows(res / "tables" / "gpu_history.csv") if r["workload"] == "full"}
    put("GpuRegressionReal", f"{gh[('G4', 'swiss')] / gh[('G3', 'swiss')]:.1f}", "G4 / G3, swiss: slowdown on real data")
    put("GpuGainSynth", f"{gh[('G3', 'synth')] / gh[('G4', 'synth')]:.2f}", "G3 / G4, synth: gain on synthetic data")

    # --- real Sentinel-1 scenes, flat and mountainous (experiments: ./run_all.sh terrain) ---
    ts = res / "tables" / "terrain_summary.json"
    todo = r"\textbf{??}"
    if ts.exists():
        s = json.loads(ts.read_text())
        al = s["all"]
        put("TerrainSites", str(al["sites"]), "real scenes benchmarked")
        put("TerrainFlat", str(s.get("flat", {}).get("sites", 0)), "flat scenes (mean slope < 3 deg)")
        put("TerrainHilly", str(s.get("hilly", {}).get("sites", 0)), "hilly scenes")
        put("TerrainMountain", str(s.get("mountainous", {}).get("sites", 0)), "mountainous scenes (> 10 deg)")
        for key, name in [("lut_x", "Lut"), ("total_x", "Total"), ("total_par_x", "TotalPar")]:
            for st in ("median", "min", "max"):
                put(f"Terrain{name}{st.capitalize()}", factor(al[key][st]), f"{key} {st} over the scenes")
            for cls, cn in [("flat", "Flat"), ("mountainous", "Mountain")]:
                if cls in s and key in s[cls]:
                    put(f"Terrain{name}{cn}", factor(s[cls][key]["median"]), f"{key} median, {cls}")
        put("TerrainLZeroMin", f"{al['L0_ns']['min'] / 1e3:.0f}", "L0 cost per pixel, us, min over scenes")
        put("TerrainLZeroMax", f"{al['L0_ns']['max'] / 1e3:.0f}", "L0 cost per pixel, us, max over scenes")
        put("TerrainLibMin", f"{al['lib1_1024_ns']['min']:.0f}", "library cost per pixel at 1024^2, ns, min")
        put("TerrainLibMax", f"{al['lib1_1024_ns']['max']:.0f}", "library cost per pixel at 1024^2, ns, max")
        tex = res / "tables" / "terrain.tex"
        if tex.exists():
            (ROOT / "tables").mkdir(exist_ok=True)
            (ROOT / "tables" / "terrain.tex").write_text(tex.read_text())
    else:
        for k in ["TerrainSites", "TerrainFlat", "TerrainHilly", "TerrainMountain", "TerrainLZeroMin", "TerrainLZeroMax",
                  "TerrainLibMin", "TerrainLibMax"] + [f"Terrain{n}{s}" for n in ("Lut", "Total", "TotalPar")
                                                       for s in ("Median", "Min", "Max", "Flat", "Mountain")]:
            put(k, todo, "terrain benchmark not run yet")

    # --- the full NISAR image on the GPU (lee_filter/app/examples/real_data.rs, library defaults:
    #     vieira 9x9 adaptive, df64; its markdown table saved as full_nisar_gpu.md) ---
    fg = res / "full_nisar_gpu.md"
    if fg.exists():
        full = {}
        for line in fg.read_text().splitlines():
            c = [x.strip() for x in line.strip("|").split("|")]
            if len(c) == 6 and c[0].startswith("full "):
                full[(c[1], c[2])] = (c[0], float(re.search(r"([\d.]+) ms", c[4]).group(1)) / 1e3,
                                      float(re.match(r"[\d.]+", c[3]).group(0)) / 1e3)
        name, warm, cold = full[("phase", "raster")]
        r_, c_ = map(int, re.search(r"(\d+)x(\d+)", name).groups())
        put("FullNisarSize", f"{r_}\\times{c_}", "full NISAR Swiss Alps image (math mode)")
        put("FullNisarMpx", f"{r_ * c_ / 1e6:.0f}", "full NISAR image, Mpx")
        put("FullNisarGpu", duration(warm), "full NISAR image, GPU df64, phase, coherence raster, warm (best of 5)")
        put("FullNisarGpuCold", duration(cold), "the same, first call (device and pipelines created)")
        put("FullNisarGpuLocal", duration(full[("phase", "local")][1]), "full NISAR image, GPU, local coherence, warm")

    m = json.loads((res / "machine.json").read_text())
    put("MachineCpu", m["cpu"], "benchmark machine")
    put("MachineThreads", str(m["logical_cpus"]), "logical CPUs")

    lines = ["% Generated by scripts/numbers.py from " + str(res.relative_to(ROOT.parent)) + ". Do not edit:",
             "% re-run the script after new experiments. Use the macros in text or math mode.", ""]
    for k, (v, note) in out.items():
        lines.append(f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}} % {note}" if "\\times" in v or "^" in v
                     else f"\\newcommand{{\\{k}}}{{{v}}} % {note}")
    a.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out} ({len(out)} macros)")
    if "Battery" in m.get("power", ""):
        print("warning: machine.json says the run was on battery power (the protocol asks for AC)")


if __name__ == "__main__":
    main()
