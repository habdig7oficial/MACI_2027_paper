#!/usr/bin/env python3
"""Tables of supplement/benchmarks.tex (every optimization, every scene) and supplement/benchmark-data.zip
(every single run), from the results of ../experiments.

    ../lee_filter/binds/python/.env/bin/python scripts/build_benchmarks.py
    cd supplement && latexmk -pdf benchmarks.tex

The medians are recomputed here from the raw runs and checked against the numbers of the page and the paper
(docs/data/benchmarks.json, itself checked against numbers.tex).
"""
import csv
import json
import math
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]  # scripts/numbers.py shadows the stdlib's `numbers`
from statistics import median  # noqa: E402

ROOT = HERE.parent
RES = ROOT.parent / "experiments" / "results" / "darwin-arm64"
OUT = ROOT / "supplement" / "generated-benchmarks"
BENCH = json.loads((ROOT / "docs" / "data" / "benchmarks.json").read_text())
SCENES = [s for s in json.loads((ROOT / "docs" / "data" / "scenes.json").read_text())["scenes"] if s["id"] != "nisar"]
SUMMARY = json.loads((RES / "tables" / "real_ablation_summary.json").read_text())
CPU = ["V0", "V1", "V2", "O1", "O6", "O7", "O8", "O11", "O12", "O13", "O14", "O19", "O20", "O25a", "O25b", "O25c"]
GPU = ["G3", "G13", "G16", "G22a", "G23a", "G23b", "G23c", "G24a", "G24b"]
STAGES = ["phase", "revise", "coarse", "idw", "select", "noise", "mmse", "total"]
TERRAIN = {"alps": "Alps", "anatolia": "Anatolia", "andes_atacama": "Andes, Atacama", "central_valley": "Central Valley, USA", "etna": "Etna",
           "ganges": "Ganges Plain", "himalaya": "Himalaya", "hungary": "Hungarian Plain", "iceland": "Iceland", "karakoram": "Karakoram",
           "netherlands": "Netherlands", "north_china": "North China Plain", "patagonia": "Patagonia", "sahara_dz": "Sahara, Algeria", "tibet": "Tibet"}
rows = lambda f: list(csv.DictReader(open(RES / f)))
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))


def tex(s):
    for a, b in (("O(n²) → O(n)", "$O(n^2)\\to O(n)$"), ("C_ck", "$C_{ck}$"), ("T(0) = 0", "$T(0)=0$"), ("ü", '\\"u'), ("%", "\\%")):
        s = s.replace(a, b)
    return s


def cost(x):
    t = f"{x:.0f}" if x >= 100 else f"{x:.2f}"
    return f"\\textbf{{{t}}}" if x >= 1.15 else f"\\slow{{{t}}}" if x < 0.95 else t


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def pct(v, p):
    v = sorted(v)
    k = (len(v) - 1) * p
    i = int(k)
    return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (k - i)


def ms(t):
    return f"{t * 1e3:.0f}" if t >= 0.1 else f"{t * 1e3:.1f}"


runs = defaultdict(list)  # (backend, scene, id) -> [row of every warm run]
for f in ("cpu_real_ablation.csv", "gpu_real_ablation.csv"):
    for r in rows(f):
        if r["kind"] == "ablation" and r["rep"] != "cold" and r["size"] == "2048":
            runs[r["backend"], r["input"].removeprefix("real:"), r["id"]].append(r)
med = {k: median(float(r["total"]) for r in v) for k, v in runs.items()}
names = {r["id"]: r["name"] for r in BENCH["rows"]}
ids = [s["id"] for s in SCENES]
classes = {c: [s["id"] for s in SCENES if s["terrain"] == c] for c in ("flat", "mountainous")}
C = lambda be, s, i: med[be, s, i] / med[be, s, "final"]


def check():
    """The costs recomputed from the runs are those of the page and the paper."""
    for r in BENCH["rows"]:
        for be, c in r["cost"].items():
            v = [terrain_cost(r["id"], be, s) for s in TERRAIN] if r["note"] else [C(be, s, r["id"]) for s in ids]
            assert abs(gm(v) / c["gm"] - 1) < 1e-9 and abs(min(v) / c["min"] - 1) < 1e-9 and abs(max(v) / c["max"] - 1) < 1e-9, (r["id"], be, gm(v), c)


# the unoptimized version and the table: 256 x 256 crops of the terrain benchmark
traw = defaultdict(list)
for f in ("cpu_terrain.csv", "cpu_terrain_par.csv"):
    for r in rows(f):
        if r["id"] in ("L0", "O17", "final") and r["rep"] != "cold" and r["size"] == "256":
            traw[r["id"], r["backend"], r["input"]].append(float(r["total"]))
tmed = {k: median(v) for k, v in traw.items()}
terrain_cost = lambda i, be, s: tmed[i, be, s] / tmed["final", be, s]


def summary(items, backends):
    out = ""
    for i in items:
        cells = [i, tex(names[i])]
        for be in backends:
            c = SUMMARY["items"][i]["cost"].get(be)
            if not c:
                cells.append("\\multicolumn{5}{c}{not used in this precision}")
                continue
            v = [C(be, s, i) for s in ids]
            cells += [cost(gm(v)), f"{c['all']['ci_lo']:.2f}--{c['all']['ci_hi']:.2f}", cost(gm([C(be, s, i) for s in classes["flat"]])),
                      cost(gm([C(be, s, i) for s in classes["mountainous"]])), f"{min(v):.2f}--{max(v):.2f}"]
        out += " & ".join(cells) + " \\\\\n"
    return out


def per_scene(be, items):
    items = [i for i in items if (be, ids[0], i) in med]
    out = ""
    for c, title in (("flat", "Flat"), ("mountainous", "Mountainous")):
        out += f"\\multicolumn{{{len(items) + 2}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\\n"
        for s in SCENES:
            if s["terrain"] == c:
                out += " & ".join([tex(s["name"]), ms(med[be, s["id"], "final"])] + [cost(C(be, s["id"], i)) for i in items]) + " \\\\\n"
        out += " & ".join(["Geometric mean", ms(gm([med[be, s, "final"] for s in classes[c]]))] + [cost(gm([C(be, s, i) for s in classes[c]])) for i in items]) + " \\\\\n\\midrule\n"
    out += " & ".join(["All scenes", ms(gm([med[be, s, "final"] for s in ids]))] + [cost(gm([C(be, s, i) for s in ids])) for i in items]) + " \\\\\n"
    return items, out


def stages(be):
    m = {(s, i, st): median(float(r[st]) for r in runs[be, s, i]) for s in ids for i in ["final"] + CPU for st in STAGES}
    n = float(runs[be, ids[0], "final"][0]["centres"])
    out = " & ".join(["\\multicolumn{2}{@{}l}{Final filter, ns per pixel}"] + [f"{gm([m[s, 'final', st] for s in ids]) / n * 1e9:.{1 if be == 'single' else 2}f}" for st in STAGES]) + " \\\\\n\\midrule\n"
    for i in CPU:
        out += " & ".join([i, tex(names[i])] + [cost(gm([m[s, i, st] / m[s, "final", st] for s in ids])) for st in STAGES]) + " \\\\\n"
    return out


def versions():
    """ns per pixel of every stage in the unoptimized version, the same with the table alone, and the final one."""
    m = defaultdict(list)
    for f, want in (("cpu_terrain.csv", ("L0", "final")), ("cpu_terrain_l0lut.csv", ("L0_LUT",))):
        for r in rows(f):
            if r["id"] in want and r["backend"] == "single" and r["size"] == "256" and r["rep"] != "cold":
                for st in STAGES:
                    m[r["id"], st, r["input"]].append(float(r[st]) / float(r["centres"]) * 1e9)
    f = lambda x: f"{x:,.0f}".replace(",", "{,}") if x >= 100 else f"{x:.1f}"
    out = ""
    for i, name in (("L0", "Unoptimized (L0)"), ("L0_LUT", "L0 with the table alone"), ("final", "Final")):
        out += " & ".join([name] + [f(gm([median(m[i, st, s]) for s in TERRAIN])) for st in STAGES]) + " \\\\\n"
    return out


def spread():
    out = ""
    for s in SCENES:
        cells = [tex(s["name"])]
        for be in ("single", "par", "gpu_df64", "gpu_f32"):
            v = [float(r["total"]) for r in runs[be, s["id"], "final"]]
            cells += [ms(median(v)), f"{ms(pct(v, .1))}--{ms(pct(v, .9))}"]
        out += " & ".join(cells) + " \\\\\n"
    return out


def terrain():
    info = {r["site"]: r for r in rows("tables/terrain.csv")}
    order = sorted(TERRAIN, key=lambda s: (info[s]["terrain"], TERRAIN[s]))
    out = ""
    us = lambda i, be, s: f"{tmed[i, be, s] * 1e3:.{0 if i != 'final' else 2}f}"
    for s in order:
        out += " & ".join([TERRAIN[s], info[s]["terrain"].capitalize(), f"{float(info[s]['slope_deg']):.1f}"] +
                          [x for be in ("single", "par") for x in (us("final", be, s), us("O17", be, s), cost(terrain_cost("O17", be, s)), us("L0", be, s), cost(terrain_cost("L0", be, s)))]) + " \\\\\n"
    out += "\\midrule\n" + " & ".join(["Geometric mean", "", ""] + [x for be in ("single", "par") for i in ("O17", "L0") for x in
                                      ((["" ] if i == "O17" else []) + ["", cost(gm([terrain_cost(i, be, s) for s in TERRAIN]))])]) + " \\\\\n"
    return out


def precision_cpu():
    own = defaultdict(list)
    for f in sorted(RES.glob("equivalence_real_*_2048.csv")):
        for r in csv.DictReader(open(f)):
            if r["kind"] == "own" and r["input"] in ids:
                own[r["id"]].append((float(r["max_abs"]), r["input"], int(r["over_1e-9"]), r["bit_identical"] == "true"))
    out, name = "", {s["id"]: tex(s["name"]) for s in SCENES}
    for i in CPU[:11] + ["O17"] + CPU[11:]:
        v = own[i]
        assert len(v) == len(ids), (i, len(v))
        same = sum(x[3] for x in v)
        worst = max(v)
        assert (same == len(v)) == SUMMARY["items"][i]["precision"]["cpu"]["bit_identical"] and sum(x[2] for x in v) == 0
        out += f"{i} & {tex(names[i])} & " + ("0 & -- & " if same == len(v) else f"{sci(worst[0])} & {name[worst[1]]} & ") + f"{same} of {len(v)} \\\\\n"
    return out


def precision_gpu():
    g = defaultdict(list)
    for r in rows("gpu_real_equivalence.csv"):
        if r["input"].removeprefix("real:") in ids:
            g[r["backend"], r["id"]].append(r)
    tot = lambda be, i, k: sum(int(r[k]) for r in g[be, i])
    base = tot("gpu_f32", "final", "off_ref")
    assert base == BENCH["gpu_off_ref"]["gpu_f32"]["centres"]
    show = lambda x: "0" if x == 0 else f"{x:.2f}" if x > 1e-3 else sci(x)
    out = ""
    for i in GPU:
        f = g["gpu_f32", i]
        net = base - tot("gpu_f32", i, "off_ref")
        d = g.get(("gpu_df64", i))
        out += " & ".join([i, tex(names[i]), show(max(float(r["max_abs"]) for r in f)), show(max(float(r["max_abs_rounding"]) for r in f)), f"{tot('gpu_f32', i, 'over_1e-3'):,}".replace(",", "{,}"),
                           f"${net:+d}$" if net else "0", show(max(float(r["max_abs"]) for r in d)) if d else "not used"]) + " \\\\\n"
    return out, base


README = """Benchmark data of "Fast InSAR Phase Filtering: Algorithmic and Computational Optimizations for the Refined Lee Filter"

One row per run. The PDF (benchmarks) defines the optimizations and explains the method.

runs/cpu_real_ablation.csv      20 Sentinel-1 crops of 2048 x 2048, one thread (single) and 11 threads (par)
runs/gpu_real_ablation.csv      the same crops on the GPU, single precision (gpu_f32) and double-float (gpu_df64)
runs/cpu_terrain.csv            15 crops of 256 x 256 (and larger, final version only): L0 (unoptimized), O17 (no table), final
runs/cpu_terrain_par.csv        O17, L0 and final on 11 threads
runs/cpu_terrain_l0lut.csv      L0 with the noise table alone (L0_LUT), one thread
  id: "final" = every optimization; any other id = the final filter without that optimization; table_build = building the noise table
  rep: "cold" = first call, left out of every median; the rest are warm runs (a number is reused in each round)
  total and the stage columns are seconds; centres = pixels in the output

precision/equivalence_real_*.csv      CPU output against the final filter; kind "own" = the optimization alone,
                                      "ablation" = with those that depend on it, "lib" = the final filter against the library
precision/equivalence_real_lut_*.csv  the same for the noise table (O17)
precision/gpu_real_equivalence.csv    GPU output against the final filter of the same precision; off_ref = pixels more
                                      than 0.001 rad from the df64 result
  max_abs is in rad; over_1e-3, over_1e-6 and over_1e-9 count pixels

scenes/terrain.csv              slope, elevation range, coherence, position and LiCSAR frame of the 15 crops of 256 x 256
scenes/machine.json             the machine
"""


def data_zip():
    files = [("runs", f) for f in ("cpu_real_ablation.csv", "gpu_real_ablation.csv", "cpu_terrain.csv", "cpu_terrain_par.csv", "cpu_terrain_l0lut.csv")]
    files += [("precision", f.name) for s in ids for f in (RES / f"equivalence_real_{s}_2048.csv", RES / f"equivalence_real_lut_{s}_2048.csv")]
    files += [("precision", "gpu_real_equivalence.csv"), ("scenes", "tables/terrain.csv"), ("scenes", "machine.json")]
    path = ROOT / "supplement" / "benchmark-data.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        def add(name, data):
            z.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
        add("benchmark-data/README.txt", README)
        for d, f in files:
            b = (RES / f).read_bytes()
            assert not any(w in b.lower() for w in (b"/users/", b"habdig", b"mateus", b"vieira")), f
            add(f"benchmark-data/{d}/{Path(f).name}", b)
    return len(files), path.stat().st_size


def main():
    check()
    if OUT.exists():
        shutil.rmtree(OUT)  # only ever written by this script
    OUT.mkdir(parents=True)
    w = lambda f, t: (OUT / f"{f}.tex").write_text(t)
    w("summary-cpu", summary(CPU, ("single", "par")))
    w("summary-gpu", summary(GPU, ("gpu_f32", "gpu_df64")))
    for be, items in (("single", CPU), ("par", CPU), ("gpu_f32", GPU), ("gpu_df64", GPU)):
        used, t = per_scene(be, items)
        w(f"scenes-{be}", t)
        w(f"head-{be}", " & ".join(["Scene", "final, ms"] + used) + " \\\\\n")
    w("stages-single", stages("single"))
    w("stages-par", stages("par"))
    w("versions", versions())
    w("spread", spread())
    w("terrain", terrain())
    w("precision-cpu", precision_cpu())
    g, off = precision_gpu()
    w("precision-gpu", g)
    count = lambda be, i: sorted({len(runs[be, s, i]) for s in ids})
    rng = lambda v: str(v[0]) if v[0] == v[-1] else f"{v[0]}--{v[-1]}"
    tcount = lambda i, be: rng(sorted({len(traw[i, be, s]) for s in TERRAIN}))
    lib = [r for f in RES.glob("equivalence_real_*_2048.csv") for r in csv.DictReader(open(f)) if r["kind"] == "lib"]
    assert all(r["bit_identical"] == "true" for r in lib)
    total = sum(len(rows(f)) for f in ("cpu_real_ablation.csv", "gpu_real_ablation.csv", "cpu_terrain.csv", "cpu_terrain_par.csv", "cpu_terrain_l0lut.csv"))
    w("values", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in {
        "RunsOne": rng(sorted({n for i in ["final"] + CPU for n in count("single", i)})), "RunsPar": rng(sorted({n for i in ["final"] + CPU for n in count("par", i)})),
        "RunsGpu": rng(count("gpu_f32", "final")), "LutRuns": tcount("O17", "single"), "LutRunsPar": tcount("O17", "par"), "PlainRuns": tcount("L0", "single"), "PlainRunsPar": tcount("L0", "par"),
        "OffRef": f"{off:,}".replace(",", "{,}"), "OffOf": f"{BENCH['gpu_off_ref']['gpu_f32']['of'] / 1e6:.1f}", "AllRuns": f"{total:,}".replace(",", "{,}"), "Threads": BENCH["threads"], "Machine": BENCH["machine"]}.items()))
    n, size = data_zip()
    print(f"tables in {OUT.relative_to(ROOT)}; {n} data files, {total} runs, {size / 1e3:.0f} kB; costs agree with the page and the paper")


if __name__ == "__main__":
    main()
