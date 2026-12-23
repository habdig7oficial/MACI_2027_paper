#!/usr/bin/env python3
"""Write numbers.tex: every number the paper quotes, as LaTeX macros, read from the experiments.

    python3 scripts/numbers.py                       # default: ../experiments/results/darwin-arm64
    python3 scripts/numbers.py --results PATH         # another machine's results folder

Re-run it after any new experiment run and recompile: the text never holds a hard-coded number.
Standard library only. The generated numbers.tex is committed, so the CI build does not need the
experiments folder.
"""
import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT.parent / "experiments" / "results" / "darwin-arm64"
TABLE_RS = ROOT.parent / "lee_filter" / "lib" / "src" / "noise" / "table.rs"

# second-tier ablation ids, with their macro names; NAMED are the ones the abstract names
# (the TierTwo range is over those only, so the range matches the sentence)
TIER2 = {"V1": "CoordLists", "O11": "IdwAcc", "O20": "FusedMmse", "O12": "IdwSoa"}
NAMED = ["V1", "O11", "O20"]


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sci(x, digits=1):
    """1.1e-09 -> 1.1\\times10^{-9} (math mode)."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=ROOT / "numbers.tex")
    a = ap.parse_args()
    res = a.results
    out = {}  # macro name -> (value, comment)

    def put(name, value, note):
        out[name] = (value, note)

    # --- ablation (synthetic 1024², one thread; rayon at 2048²) ---
    abl1 = {r["id"]: float(r["cost ×"]) for r in rows(res / "tables" / "ablation_synth_1024_single.csv")}
    ablp = {r["id"]: float(r["cost ×"]) for r in rows(res / "tables" / "ablation_synth_2048_par.csv")}
    put("NumOpts", str(len(abl1)), "optimizations in the ablation")
    put("LutSpeedup", factor(abl1["O17"]), "O17 ablation cost, synth 1024^2, 1 thread")
    put("LutSpeedupPar", factor(ablp["O17"]), "O17 ablation cost, synth 2048^2, rayon")
    for i, name in TIER2.items():
        put(f"Abl{name}", factor(abl1[i]), f"{i} ablation cost, 1 thread")
    t2 = [abl1[i] for i in NAMED]
    put("TierTwoMin", f"{min(t2):.1f}", "smallest ablation cost of NAMED")
    put("TierTwoMax", f"{max(t2):.1f}", "largest ablation cost of NAMED")
    rest = [v for i, v in abl1.items() if i != "O17" and i not in TIER2]
    put("RestBand", f"{max(abs(v - 1) for v in rest) * 100:.0f}", "max |cost - 1| of the rest, in %")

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
    put("LutErr", sci(worst["O17"][0]), "O17 vs per-pixel integration, rad")

    # --- the LUT itself ---
    n = int(re.search(r"DEFAULT_N:\s*usize\s*=\s*(\d+)", TABLE_RS.read_text()).group(1))
    put("LutN", str(n), "default table size (lib::noise::NoiseTable::DEFAULT_N)")
    tp = [r for r in rows(res / "table_precision.csv") if int(r["n"]) == n]
    put("LutTableErr", sci(max(float(r["psi_max_abs"]) for r in tp)), f"max |dpsi_xi| of the table at N = {n}, rad")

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
