#!/usr/bin/env python3
"""Images and tables of supplement/supplement.tex, the printable version of the page in docs/.

    ../lee_filter/binds/python/.env/bin/python scripts/build_supplement.py
    cd supplement && latexmk -pdf supplement.tex

Everything is read from docs/ (run scripts/build_site.py first), so the PDF and the page show the same
numbers. Nothing written here names the authors; supplement.tex has the paper's blind review switch.
"""
import datetime as dt
import gzip
import json
import logging
import math
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]  # scripts/numbers.py shadows the stdlib's `numbers`
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = HERE.parent
DOCS, OUT = ROOT / "docs", ROOT / "supplement" / "generated"
DATA = json.loads((DOCS / "data" / "scenes.json").read_text())
BENCH = json.loads((DOCS / "data" / "benchmarks.json").read_text())
WIN = json.loads((DOCS / "data" / "windows.json").read_text())
N, LEVELS = DATA["size"], DATA["levels"]
PAL = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in DATA["colours"]] + [[190, 190, 190]], "u1")  # last: no data
STEP, ZOOM = 3, 256  # overview: every STEP-th pixel; enlarged: ZOOM x ZOOM pixels at the centre
Z0 = (N - ZOOM) // 2
# (scene, direction in degrees or None for the 5x5 window): the example is the pixel nearest to the centre of the scene
EXAMPLES = [("alborz", 0), ("pyrenees", 45), ("nisar", 90), ("hungary", 135), ("sahara_dz", 27), ("caucasus", None)]
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "axes.formatter.use_mathtext": True, "font.size": 7,
                     "pdf.fonttype": 42, "axes.unicode_minus": False, "axes.linewidth": 0.5})


def levels(site, kind):
    """The phase step (0 .. LEVELS-1, or LEVELS: no data) of every pixel, from the page's lossless image."""
    a = np.asarray(Image.open(DOCS / "img" / f"{site}_{kind}.webp").convert("RGBA")).astype(int)
    code = {int(r) << 16 | int(g) << 8 | int(b): i for i, (r, g, b) in enumerate(PAL[:-1])}
    keys = np.array(sorted(code))
    rgb = a[..., 0] << 16 | a[..., 1] << 8 | a[..., 2]
    at = np.searchsorted(keys, rgb).clip(0, len(keys) - 1)
    q = np.array([code[k] for k in keys])[at]
    q[a[..., 3] == 0] = LEVELS
    assert (keys[at] == rgb)[q < LEVELS].all(), (site, kind)
    return q.astype("u1")


def save(q, name):
    im = Image.fromarray(q, "P")
    im.putpalette(PAL.tobytes())
    im.save(OUT / f"{name}.png", optimize=True)


def deg(x, pos, neg, d):
    return f"{abs(x):.{d}f}$^\\circ$ {neg if x < 0 else pos}"


def maps(s):
    fig, (a, b) = plt.subplots(2, 1, figsize=(2.55, 3.5), height_ratios=[1.02, 2.4])
    rings = [np.array([p.split() for p in r.split("L")], float) for r in DATA["world"].strip("MZ").split("ZM")]
    a.add_collection(PolyCollection([np.c_[r[:, 0] - 180, 90 - r[:, 1]] for r in rings], facecolor="#b9adbd", edgecolor="none"))
    a.plot(s["centre"][1], s["centre"][0], "o", ms=4, mfc="#d5432a", mec="k", mew=0.4)
    a.set(xlim=(-180, 180), ylim=(-60, 85), xticks=[], yticks=[], aspect="equal")
    south, west, north, east = s["relief"]["box"]
    g = Image.open(DOCS / "img" / f"{s['id']}_relief.webp").convert("RGBA")
    white = Image.new("RGBA", g.size, "white")
    b.imshow(np.asarray(Image.alpha_composite(white, g).convert("L")), cmap="gray", vmin=0, vmax=255, extent=(west, east, south, north),
             aspect=(s["relief"]["h"] / (north - south)) / (s["relief"]["w"] / (east - west)), interpolation="nearest")
    c = np.array(s["corners"] + s["corners"][:1])
    b.fill(c[:, 1], c[:, 0], fc="#d5432a30", ec="#d5432a", lw=1.2)
    b.set_xticks(range(math.ceil(west), math.ceil(east)), [deg(x, "E", "W", 0) for x in range(math.ceil(west), math.ceil(east))])
    b.set_yticks(range(math.ceil(south), math.ceil(north)), [deg(y, "N", "S", 0) for y in range(math.ceil(south), math.ceil(north))])
    b.tick_params(length=2, width=0.5)
    fig.tight_layout(pad=0.2, h_pad=0.6)
    fig.savefig(OUT / f"{s['id']}_map.pdf", dpi=300, bbox_inches="tight", pad_inches=0.02, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)


def example(site, angle):
    """The unfiltered and filtered 11x11 pixels of one example, with the window outlined."""
    k = WIN["omni"] if angle is None else next(i for i, w in enumerate(WIN["windows"]) if w["angle_deg"] is not None and abs(w["angle_deg"] - angle) < 0.01)
    q = np.frombuffer(gzip.decompress((DOCS / "data" / f"{site}_windows.bin").read_bytes()), "u1").reshape(N, N)
    r, c = np.nonzero(q == k)
    i = np.argmin((r - (N - 1) / 2) ** 2 + (c - (N - 1) / 2) ** 2)
    r, c = int(r[i]), int(c[i])
    pts = {(x + 5, y + 5) for x, y in WIN["windows"][k]["points"]}
    fig, axes = plt.subplots(1, 2, figsize=(3.1, 1.62))
    for ax, kind, title in zip(axes, ("before", "after"), ("Unfiltered", "Filtered")):
        rgb = PAL[levels(site, kind)[r - 5:r + 6, c - 5:c + 6]] / 255
        rgb = np.array([[rgb[y, x] if (x, y) in pts else rgb[y, x] * 0.45 + 0.55 for x in range(11)] for y in range(11)])
        ax.imshow(rgb, extent=(0, 11, 11, 0), interpolation="nearest")
        for x, y in pts:
            for (nx, ny), seg in (((x - 1, y), ((x, x), (y, y + 1))), ((x + 1, y), ((x + 1, x + 1), (y, y + 1))),
                                  ((x, y - 1), ((x, x + 1), (y, y))), ((x, y + 1), ((x, x + 1), (y + 1, y + 1)))):
                if (nx, ny) not in pts:
                    ax.plot(*seg, color="#d5432a", lw=1.3, solid_capstyle="projecting")
        ax.plot([5.15, 5.85, 5.85, 5.15, 5.15], [5.15, 5.15, 5.85, 5.85, 5.15], color="k", lw=1.8)
        ax.plot([5.15, 5.85, 5.85, 5.15, 5.15], [5.15, 5.15, 5.85, 5.85, 5.15], color="w", lw=0.8)
        ax.set(xticks=[], yticks=[], xlim=(-0.1, 11.1), ylim=(11.1, -0.1))
        ax.set_title(title, fontsize=7, pad=3)
    fig.tight_layout(pad=0.2, w_pad=0.8)
    name = f"window_{site}"
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
    what = "$5\\times5$ window without direction" if angle is None else f"directional window at {angle}\\textdegree"
    return name, site, f"{what}, {len(pts)} pixels; centre at column {c + 1}, row {r + 1}"


def images(s):
    for kind in ("before", "after"):
        q = levels(s["id"], kind)
        assert q.shape == (N, N)
        save(q[::STEP, ::STEP].copy(), f"{s['id']}_{kind}")
        save(q[Z0:Z0 + ZOOM, Z0:Z0 + ZOOM].copy(), f"{s['id']}_{kind}_zoom")
    maps(s)


# ---- LaTeX
def tex(s):
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("ü", r"\"u"), ("²", r"\textsuperscript{2}"), ("→", r"$\to$")):
        s = s.replace(a, b)
    return s


num = lambda x: f"{x:,}".replace(",", "{,}")
day = lambda s: f"{(d := dt.date.fromisoformat(s)).day} {d:%b %Y}"
ms = lambda x: f"{x / 1000:.2f}~s" if x >= 1000 else f"{x:.0f}~ms" if x >= 100 else f"{x:.1f}~ms"
cut = lambda s: 100 * (1 - s["stats"]["residues_after"] / s["stats"]["residues_before"])
angle = lambda x, p, n: f"{abs(x):.5f}\\textdegree~{n if x < 0 else p}"


def signed(x, d):
    x = 0.0 if abs(x) < 0.5 * 10 ** -d else x
    return f"${x:.{d}f}$"


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def scene_tex(s):
    q, t, nisar = s["stats"], s["time_ms"], s["id"] == "nisar"
    rows = lambda r: "".join(f"{a} & {b} \\\\\n" for a, b in r)
    quality = rows([
        ("Phase residues", f"{num(q['residues_before'])} $\\to$ {num(q['residues_after'])} ($-${cut(s):.1f}\\%)"),
        ("Loops with a residue", f"{100 * q['residues_before'] / q['loops']:.2f}\\% $\\to$ {100 * q['residues_after'] / q['loops']:.2f}\\%"),
        ("Pseudo-coherence", f"{q['pseudo_before']:.3f} $\\to$ {q['pseudo_after']:.3f}"),
        ("Pixels changed by more than 90\\textdegree", f"{q['changed_pct']:.2f}\\%"),
        ("Spread of the removed phase", f"{q['removed_std_rad']:.3f}~rad"),
        ("Mean phase shift", f"{signed(q['bias_rad'], 4)}~rad")])
    info = [("Terrain", "Flat" if s["terrain"] == "flat" else "Mountainous"),
            ("Elevation, 99.8\\% of the pixels", f"{signed(s['elev_m'][0], 0)} to {signed(s['elev_m'][1], 0)}~m")]
    if s["slope_mean_deg"] is not None:
        info[0] = (info[0][0], f"{info[0][1]}, mean slope {s['slope_mean_deg']:.1f}\\textdegree")
    info += [("Size on the ground", f"${s['extent_km'][0]:.1f}\\times{s['extent_km'][1]:.1f}$~km"),
             ("Mean coherence of the product", f"{s['coherence_mean']:.3f}"), ("Pixels with data", f"{q['valid_pct']:.2f}\\%"),
             ("Looks given to the filter, $L$", f"{s['looks']:g}"), ("Satellite", f"{s['sensor']}, {s['pass']}"),
             ("Images", f"{day(s['dates'][0])} and {day(s['dates'][1])} ({s['days']} days)")]
    n = BENCH["nisar_full"]
    time = [("Full image, GPU (df64)", f"{n['gpu'].replace(' ', '~')}\\textsuperscript{{*}}")] if nisar else [
        ("CPU, one thread / %d threads" % BENCH["threads"], f"{ms(t['single'])} / {ms(t['par'])}"), ("GPU, df64 / f32", f"{ms(t['gpu_df64'])} / {ms(t['gpu_f32'])}")]
    coords = "".join(f"{p} & {angle(a, 'N', 'S')} & {angle(o, 'E', 'W')} \\\\\n" for p, (a, o) in
                     zip(("Top left", "Top right", "Bottom right", "Bottom left", "Centre"), s["corners"] + [s["centre"]]))
    product = s["product"].replace("COMET-LiCSAR frame ", "LiCSAR frame ") + (f", pair {s['source'].split('/')[-2]}" if s["source"] else "")
    note = (f"\\textsuperscript{{*}}The whole image of ${n['size'].replace(' × ', chr(92) + 'times ')}$ pixels with the library's default settings "
            "(adaptive $9\\times9$ windows, coherence from the product), not this crop. The image is in radar geometry: its position is approximate, "
            "computed from the product's geolocation grid and elevation model.") if nisar else "The corners are the outer edges of the image, exact on the product's WGS~84 grid."
    return (f"\\scene{{{s['id']}}}{{{tex(s['name'])}}}{{%\n{quality}}}{{%\n{rows(info)}}}{{%\n{rows(time)}}}{{%\n{coords}}}"
            f"{{\\texttt{{\\seqsplit{{{tex(product).replace(' ', '} ' + chr(92) + 'seqsplit{')}}}}}. {note}}}\n")


def summary_tex(scenes):
    return "".join(f"\\hyperref[scene:{s['id']}]{{{tex(s['name'])}}} & {dict(flat='Flat', mountainous='Mountainous', nisar='Mountainous')[s['terrain']]} & {s['coherence_mean']:.2f} & "
                   f"{num(s['stats']['residues_before'])} & {num(s['stats']['residues_after'])} & {cut(s):.1f}\\% & {s['stats']['pseudo_before']:.3f} & {s['stats']['pseudo_after']:.3f} & "
                   f"\\pageref{{scene:{s['id']}}} \\\\\n" for s in scenes)


def bench_tex(kind, backends, precisions):
    f = lambda x: f"{x:.0f}" if x >= 100 else f"{x:.2f}"
    names = {"C_ck": "$C_{ck}$", "T(0) = 0": "$T(0)=0$", "O(n²) → O(n)": "$O(n^2)\\to O(n)$"}
    out = ""
    for r in BENCH["rows"]:
        if r["kind"] != kind:
            continue
        name = r["name"]
        keep = {f"@{i}@": v for i, v in enumerate(names.values())}
        for i, k in enumerate(names):
            name = name.replace(k, f"@{i}@")
        name = tex(name)
        for k, v in keep.items():
            name = name.replace(k, v)
        cells = [r["id"], name + ("\\textsuperscript{a}" if r["note"] else "")]
        for be in backends:
            c = r["cost"].get(be)
            cells += [f(c["gm"]), f"{f(c['min'])}--{f(c['max'])}"] if c else ["\\multicolumn{2}{c}{not used}"]
        for be in precisions:
            p = r["precision"].get(be)
            cells.append(("not used" if kind == "gpu" else "not measured") if not p else "identical" if p["identical"] else
                         f"{p['max']:.2f}\\textsuperscript{{b}}" if p["max"] > 1e-3 else sci(p["max"]))
        out += " & ".join(cells) + " \\\\\n"
    return out


def main():
    if OUT.exists():
        shutil.rmtree(OUT)  # only ever written by this script
    OUT.mkdir(parents=True)
    scenes = DATA["scenes"]
    with ProcessPoolExecutor(6) as ex:
        ex_ = [ex.submit(example, *e) for e in EXAMPLES]
        list(ex.map(images, scenes))
        examples = [e.result() for e in ex_]
    name = {s["id"]: tex(s["name"]) for s in scenes}
    w = lambda f, t: (OUT / f).write_text(t)
    w("scenes.tex", "".join(map(scene_tex, scenes)))
    w("summary.tex", summary_tex(scenes))
    w("cpu.tex", bench_tex("cpu", ("single", "par"), ("cpu",)))
    w("gpu.tex", bench_tex("gpu", ("gpu_f32", "gpu_df64"), ("gpu_f32", "gpu_df64")))
    w("windows.tex", "".join(f"\\window{{{f}}}{{{name[i]}: {t}.}}\n" for f, i, t in examples))
    fig = np.arange(LEVELS, dtype="u1")[None]
    save(np.repeat(fig, 2, 0), "scale")
    g = BENCH["gpu_off_ref"]["gpu_f32"]
    cuts = [cut(s) for s in scenes]
    values = {"Machine": BENCH["machine"], "Threads": BENCH["threads"], "NumScenes": len(scenes), "NumFlat": BENCH["scenes"]["flat"], "NumMountain": BENCH["scenes"]["mountainous"],
              "TerrainScenes": BENCH["terrain_scenes"], "GpuOff": f"{100 * g['centres'] / g['of']:.3f}", "CutMin": f"{min(cuts):.0f}", "CutMax": f"{max(cuts):.0f}",
              "Side": N, "Step": STEP, "Zoom": ZOOM, "Levels": LEVELS, "ZoomA": f"{Z0 / N:.5f}", "ZoomB": f"{(Z0 + ZOOM) / N:.5f}"}
    w("values.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
    print(f"{len(scenes)} scenes, {sum(f.stat().st_size for f in OUT.iterdir()) / 1e6:.1f} MB in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
