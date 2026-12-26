#!/usr/bin/env python3
"""Build the data and images of the supplementary page (docs/): unfiltered and filtered phase of every
scene, statistics, coordinates, minimaps, and the full benchmark table.

    ../lee_filter/binds/python/.env/bin/python scripts/build_site.py            # everything
    ../lee_filter/binds/python/.env/bin/python scripts/build_site.py alborz     # some scenes' images
    ../lee_filter/binds/python/.env/bin/python scripts/build_site.py --data     # benchmark table only

The filter runs with the paper's settings: vieira 11x11, strip width 3, coherence estimated from the
phase, f64 on the CPU. Its output loses a 5-pixel border, so the unfiltered image is cropped to the same
2038x2038 pixels. Images are lossless WebP with LEVELS phase steps (lossy compression changes noise);
every statistic is computed from the arrays, not from the images. The page itself (index.html, app.css,
app.js) is written by hand and only reads docs/data/*.json.
"""
import csv
import datetime as dt
import gzip
import json
import math
import re
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]  # scripts/numbers.py shadows the stdlib's `numbers`
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = HERE.parent
IC = ROOT.parent
EXP, LEE = IC / "experiments", IC / "lee_filter"
RES = EXP / "results" / "darwin-arm64"
DOCS = ROOT / "docs"
SIZE, E, LEVELS = 2048, 5, 32  # crop side, border lost by the 11x11 window, phase steps in the images
sys.path.append(str(EXP / "analysis"))

NAMES = {
    "alborz": "Alborz, Iran", "anatolia": "Southeastern Anatolia, Türkiye", "caucasus": "Caucasus", "great_plains": "Great Plains, USA",
    "hindu_kush": "Hindu Kush", "hungary": "Hungarian Plain", "indus_plain": "Indus Plain", "japan_alps": "Japanese Alps",
    "kazakh_steppe": "Kazakh Steppe", "manitoba": "Manitoba, Canada", "north_china": "North China Plain", "pamir": "Pamir",
    "pyrenees": "Pyrenees", "rockies": "Rocky Mountains, USA", "russian_plain": "Russian Plain", "sahara_dz": "Sahara, Algeria",
    "sierra_nevada": "Sierra Nevada, USA", "southern_alps_nz": "Southern Alps, New Zealand", "ukraine_steppe": "Ukrainian Steppe",
    "western_siberia": "Western Siberia",
}


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def residues(psi, ok):
    """Non-zero 2x2 loop integrals of the wrapped phase among valid pixels, and the loops counted
    (as `residues` of lee_filter/scripts/compare_swiss_alps.py, with a mask)."""
    s = (wrap(psi[:-1, 1:] - psi[:-1, :-1]) + wrap(psi[1:, 1:] - psi[:-1, 1:])
         + wrap(psi[1:, :-1] - psi[1:, 1:]) + wrap(psi[:-1, :-1] - psi[1:, :-1]))
    m = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    return int((np.abs(s[m]) > np.pi).sum()), int(m.sum())


def pseudo_coherence(psi, ok, k=3):
    """Lee 2020 eq. 12: mean |3x3 average of e^{j psi}|, over windows without invalid pixels."""
    def box(a):
        c = np.cumsum(np.cumsum(np.pad(a, ((1, 0), (1, 0))), 0), 1)
        return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    full = box(ok.astype(float)) > k * k - 0.5
    return float((np.abs(box(np.exp(1j * psi) * ok)) / (k * k))[full].mean())


def colours():
    from matplotlib import colormaps
    return (colormaps["twilight"]((np.arange(LEVELS) + 0.5) / LEVELS)[:, :3] * 255).round().astype("u1")


def save_phase(psi, ok, path, thumb=None):
    lut = colours()
    q = np.floor((psi + np.pi) / (2 * np.pi) * LEVELS).astype(int) % LEVELS
    rgba = np.dstack([lut[q], np.where(ok, 255, 0).astype("u1")])
    im = Image.fromarray(rgba if not ok.all() else rgba[..., :3])
    im.save(path, "webp", lossless=True, quality=90, method=5)
    if thumb:  # one 512-pixel piece at half size: a whole scene this small would average the noise away
        c = rgba.shape[0] // 2
        im.crop((c - 160, c - 160, c + 160, c + 160)).convert("RGB").save(thumb, "webp", quality=80)


def save_relief(h, dx_m, dy_m, path, wh):
    """Shaded relief (light from the north-west), nodata transparent, resized to wh."""
    ok = np.isfinite(h)
    f = np.where(ok, h, np.nanmedian(h))
    gy, gx = np.gradient(f, dy_m, dx_m)  # rows go south: gy > 0 rises southwards
    z = 3.0  # vertical exaggeration
    nx, ny, nz = -gx * z, gy * z, np.ones_like(f)
    n = np.sqrt(nx**2 + ny**2 + nz**2)
    alt, az = math.radians(45), math.radians(315)
    s = (nx * math.sin(az) * math.cos(alt) + ny * math.cos(az) * math.cos(alt) + nz * math.sin(alt)) / n
    g = (np.clip(s, 0, 1) * 235 + 15).astype("u1")
    im = Image.fromarray(np.dstack([g, g, g, np.where(ok, 255, 0).astype("u1")]))
    im.resize(wh, Image.LANCZOS).save(path, "webp", quality=82)


def elevation(h):
    """Elevation range without the 0.1% lowest and highest pixels: the LiCSAR models have a few spikes
    (Alborz: down to -739 m, on a coast at -28 m), which the plain minimum and maximum would report."""
    return [float(x) for x in np.percentile(h[np.isfinite(h) & (h != 0)], [0.1, 99.9])]


def km(a, b):
    """Great-circle distance between (lat, lon) points, km."""
    p, q = (np.radians(v) for v in (a, b))
    d = np.sin((q[0] - p[0]) / 2) ** 2 + np.cos(p[0]) * np.cos(q[0]) * np.sin((q[1] - p[1]) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(d)))


def phase_stats(before, after, ok):
    rb, loops = residues(before, ok)
    ra, _ = residues(after, ok)
    d = np.exp(1j * (after - before))[ok]
    m = d.mean()
    return {
        "residues_before": rb, "residues_after": ra, "loops": loops,
        "pseudo_before": pseudo_coherence(before, ok), "pseudo_after": pseudo_coherence(after, ok),
        "changed_pct": float(100 * (np.abs(np.angle(d)) > np.pi / 2).mean()),
        "removed_std_rad": float(np.sqrt(-2 * np.log(np.abs(m)))), "bias_rad": float(np.angle(m)),
        "valid_pct": float(100 * ok.mean()),
    }


def save_windows(z, rho, ok, path):
    """The window the filter averaged at every pixel, one byte each (0-19: direction, 20: the 5x5 window
    without direction, 255: no data), gzipped; the page unpacks it itself, hence the .bin name.
    Checked against the filter: with no coherence raster, the |rho| it reports is the homogeneity
    |<e^{j psi}>| of the window it chose, recomputed here from the window's own pixels."""
    import insar_phase_filter as f
    masks = f.MaskList(size=11)
    *_, q, mag = f.sar_filter(z, size=11, device="cpu")
    assert np.array_equal(mag, rho), path
    u = np.exp(1j * np.angle(z.astype("c16")))
    n = u.shape[0] - 2 * E
    for k in range(masks.num_windows() + 1):
        r, c = np.nonzero(q == k)
        s = sum(u[r + E + dy, c + E + dx] for dx, dy in masks.window(k)) / masks.len(k)
        assert np.abs(np.abs(s) - rho[r, c]).max(initial=0) < 1e-13, (path, k)
    assert q.shape == (n, n)
    path.write_bytes(gzip.compress(np.where(ok, q, 255).astype("u1").tobytes(), 9, mtime=0))


def windows_json():
    """Pixels (dx, dy) and direction of every window; dy grows downwards, angles are counter-clockwise."""
    import insar_phase_filter as f
    m = f.MaskList(size=11)
    k = m.num_windows()
    return {"side": 11, "omni": k, "windows": [
        {"points": [[int(x), int(y)] for x, y in m.window(q)], "angle_deg": None if q == k else round(math.degrees(m.screen_angle(q)), 3)}
        for q in range(k + 1)]}


def run_filter(z, looks, site):
    import insar_phase_filter as f
    after, _, rho, _ = f.lee2020_filter(z, f.NoiseStats(looks), size=11, width=3.0, coherence=None, device="cpu")
    ok = (z != 0)[E:-E, E:-E]
    save_windows(z, rho, ok, DOCS / "data" / f"{site}_windows.bin")
    return np.angle(z).astype(float)[E:-E, E:-E], after, ok


def timings():
    """Median warm time (ms) of the final filter per scene and backend."""
    t = {}
    for name in ("cpu_real_ablation.csv", "gpu_real_ablation.csv"):
        for r in csv.DictReader(open(RES / name)):
            if r["id"] == "final" and r["rep"] != "cold" and r["size"] == str(SIZE):
                t.setdefault((r["input"].removeprefix("real:"), r["backend"]), []).append(float(r["total"]) * 1e3)
    return {k: float(np.median(v)) for k, v in t.items()}


def licsar_scene(site):
    import rasterio
    meta = json.loads((EXP / "data" / "real" / f"{site}.json").read_text())
    c = meta["crops"][str(SIZE)]
    z = np.fromfile(EXP / "data" / "real" / f"{site}_{SIZE}.c64", "<c8").reshape(SIZE, SIZE)
    before, after, ok = run_filter(z, meta["looks"], site)
    save_phase(before, ok, DOCS / "img" / f"{site}_before.webp")
    save_phase(after, ok, DOCS / "img" / f"{site}_after.webp", DOCS / "img" / f"{site}_thumb.webp")

    raw = EXP / "data" / "licsar" / "raw" / meta["frame"]
    with rasterio.open(raw / f"{meta['pair']}.geo.diff_unfiltered_pha.tif") as d:
        tf, shape = d.transform, d.shape
        assert d.crs.to_epsg() == 4326
        psi = d.read(1, window=((c["row"] + E, c["row"] + E + 64), (c["col"] + E, c["col"] + E + 64)))
    sel = ok[:64, :64]  # the crop is where the metadata says: its phase is the raster's phase
    assert not sel.any() or np.abs(wrap(psi[sel] - before[:64, :64][sel])).max() < 1e-4, site
    n = SIZE - 2 * E
    at = lambda r, q: [float(tf.f + tf.e * r), float(tf.c + tf.a * q)]  # outer edge of pixel (r, q)
    r0, q0 = c["row"] + E, c["col"] + E
    corners = [at(r0, q0), at(r0, q0 + n), at(r0 + n, q0 + n), at(r0 + n, q0)]
    centre = at(r0 + n / 2, q0 + n / 2)
    assert abs(centre[0] - c["lat"]) < abs(tf.e) and abs(centre[1] - c["lon"]) < abs(tf.a), site

    with rasterio.open(raw / f"{meta['frame']}.geo.hgt.tif") as d:
        elev = elevation(d.read(1, window=((r0, r0 + n), (q0, q0 + n))).astype(float))
        k = max(1, max(d.shape) // 900)
        h = d.read(1, out_shape=(d.height // k, d.width // k)).astype(float)
        if d.nodata is not None:
            h[h == d.nodata] = np.nan
    h[h == 0] = np.nan  # LiCSAR writes 0 outside the frame
    ns, ew = 111320 * abs(tf.e) * shape[0], 111320 * math.cos(math.radians(centre[0])) * tf.a * shape[1]
    w = 420 if ew >= ns else round(420 * ew / ns)
    save_relief(h, ew / h.shape[1], ns / h.shape[0], DOCS / "img" / f"{site}_relief.webp", (w, round(w * ns / ew)))
    a, b = (dt.datetime.strptime(x, "%Y%m%d").date() for x in meta["pair"].split("_"))
    return {
        "id": site, "name": NAMES[site], "terrain": c["terrain"], "sensor": "Sentinel-1 (C-band)",
        "product": f"COMET-LiCSAR frame {meta['frame']}", "pass": {"A": "ascending", "D": "descending"}[meta["frame"][3]],
        "dates": [a.isoformat(), b.isoformat()], "days": (b - a).days, "source": meta["source"], "looks": meta["looks"],
        "coords": "exact", "corners": corners, "centre": centre, "pixel_deg": tf.a,
        "extent_km": [km(corners[0], corners[1]), km(corners[0], corners[3])],
        "slope_mean_deg": c["slope_mean_deg"], "elev_m": elev, "coherence_mean": c["coherence_mean"],
        "stats": phase_stats(before, after, ok),
        "relief": {"w": w, "h": round(w * ns / ew), "box": [tf.f + tf.e * shape[0], tf.c, tf.f, tf.c + tf.a * shape[1]]},
    }


def nisar_scene():
    """The central crop of the NISAR image of the paper's introduction. It is in radar geometry, so every
    pixel is geolocated with the product's own grids: position(height, time, range) at the height its
    elevation model gives for that pixel."""
    import h5py
    from rasterio.warp import transform
    from scipy.interpolate import RegularGridInterpolator, griddata
    m = json.loads((LEE / "target" / "real_data" / "swiss_alps.json").read_text())
    R, C = m["rows"], m["cols"]
    r0, q0 = (R - SIZE) // 2, (C - SIZE) // 2
    big = np.memmap(LEE / "target" / "real_data" / "swiss_alps.c64", "<c8", "r", shape=(R, C))
    z = np.array(big[r0:r0 + SIZE, q0:q0 + SIZE])
    before, after, ok = run_filter(z, m["looks"], "nisar")
    save_phase(before, ok, DOCS / "img" / "nisar_before.webp")
    save_phase(after, ok, DOCS / "img" / "nisar_after.webp", DOCS / "img" / "nisar_thumb.webp")
    coh = np.memmap(LEE / "target" / "real_data" / "swiss_alps.coh.f32", "<f4", "r", shape=(R, C))[r0 + E:r0 + SIZE - E, q0 + E:q0 + SIZE - E]
    with h5py.File(LEE / "inputs" / "swiss_alps.h5") as f:
        g, i = f["science/LSAR/RIFG/metadata/geolocationGrid"], f["science/LSAR/RIFG/swaths/frequencyA/interferogram"]
        axes = (g["heightAboveEllipsoid"][:], g["zeroDopplerTime"][:], g["slantRange"][:])
        X, Y = (RegularGridInterpolator(axes, g[k][:]) for k in ("coordinateX", "coordinateY"))
        epsg = int(g["epsg"][()])
        tt, rr = i["zeroDopplerTime"][:], i["slantRange"][:]
        dem = i["digitalElevationModel"][:].astype(float)
        granule = f["science/LSAR/identification/granuleId"][()].decode()
    dem[~np.isfinite(dem) | (dem < -500)] = np.nan
    med = float(np.nanmedian(dem))

    def latlon(r, q):
        r, q = np.asarray(r), np.asarray(q)
        h = np.where(np.isfinite(dem[r, q]), dem[r, q], med)
        p = np.stack([h, tt[r], rr[q]], -1)
        lon, lat = transform(f"EPSG:{epsg}", "EPSG:4326", X(p).tolist(), Y(p).tolist())
        return np.array(lat), np.array(lon)

    a, b, c, d = r0 + E, q0 + E, r0 + SIZE - E - 1, q0 + SIZE - E - 1
    lat, lon = latlon([a, a, c, c, (a + c) // 2], [b, d, d, b, (b + d) // 2])
    pts = [[float(x), float(y)] for x, y in zip(lat, lon)]
    # relief of the whole image on a regular lat/lon grid
    rs, qs = np.meshgrid(np.linspace(0, R - 1, 420).astype(int), np.linspace(0, C - 1, 420).astype(int), indexing="ij")
    la, lo = latlon(rs.ravel(), qs.ravel())
    s, w_, n_, e_ = la.min(), lo.min(), la.max(), lo.max()
    ns, ew = 111320 * (n_ - s), 111320 * math.cos(math.radians((n_ + s) / 2)) * (e_ - w_)
    w, hh = (420, round(420 * ns / ew)) if ew >= ns else (round(420 * ew / ns), 420)
    glon, glat = np.meshgrid(np.linspace(w_, e_, w), np.linspace(n_, s, hh))
    from matplotlib.path import Path as Poly
    edge = [(0, q) for q in range(0, C, 200)] + [(r, C - 1) for r in range(0, R, 200)] + [(R - 1, q) for q in range(C - 1, -1, -200)] + [(r, 0) for r in range(R - 1, -1, -200)]
    ela, elo = latlon(*zip(*edge))
    H = griddata((lo, la), np.nan_to_num(dem[rs, qs].ravel(), nan=med), (glon, glat))
    H[~Poly(np.c_[elo, ela]).contains_points(np.c_[glon.ravel(), glat.ravel()]).reshape(H.shape)] = np.nan
    save_relief(H, ew / w, ns / hh, DOCS / "img" / "nisar_relief.webp", (w, hh))
    crop = dem[a:c + 1, b:d + 1]
    return {
        "id": "nisar", "name": "Swiss Alps (NISAR)", "terrain": "nisar", "sensor": "NISAR (L-band)", "product": granule,
        "pass": "descending" if "_D_" in granule else "ascending", "dates": ["2026-09-08", "2026-09-20"], "days": 12, "source": None, "looks": m["looks"],
        "coords": "approximate", "corners": pts[:4], "centre": pts[4], "extent_km": [km(pts[0], pts[1]), km(pts[0], pts[3])],
        "slope_mean_deg": None, "elev_m": elevation(crop), "coherence_mean": float(coh.mean()),
        "stats": phase_stats(before, after, ok), "relief": {"w": w, "h": hh, "box": [float(s), float(w_), float(n_), float(e_)]},
    }


def world_svg():
    """Natural Earth 1:110m land (public domain) as one path; x = lon + 180, y = 90 - lat."""
    cache = EXP / "data" / "site" / "ne_110m_land.geojson"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        url = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
        cache.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    d = []
    for f in json.loads(cache.read_text())["features"]:
        g = f["geometry"]
        for poly in [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]:
            for ring in poly:
                d.append("M" + "L".join(f"{x + 180:.1f} {90 - y:.1f}" for x, y in ring) + "Z")
    return "".join(d)


def macros():
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\} %", (ROOT / "numbers.tex").read_text()))


def benchmarks():
    """Every optimization on every backend, from the files scripts/numbers.py reads, checked against
    the macros it wrote: the page and the paper cannot disagree."""
    ra = json.loads((RES / "tables" / "real_ablation_summary.json").read_text())
    terrain = {r["site"]: r["terrain"] for r in csv.DictReader(open(RES / "tables" / "terrain.csv"))}
    runs = {}
    for name in ("cpu_terrain.csv", "cpu_terrain_par.csv"):
        for r in csv.DictReader(open(RES / name)):
            if r["id"] in ("L0", "O17", "final") and r["rep"] != "cold" and r["size"] == "256":
                runs.setdefault((r["id"], r["backend"], r["input"]), []).append(float(r["total"]))
    med = {k: float(np.median(v)) for k, v in runs.items()}
    gm = lambda v: float(np.exp(np.mean(np.log(v))))
    m, out = macros(), []

    def row(i, name, kind, cost, prec, note=""):
        out.append({"id": i, "name": name, "kind": kind, "cost": cost, "precision": prec, "note": note})

    for i, name in (("L0", "Unoptimized Rust: every optimization removed"), ("O17", "Noise lookup table")):
        cost = {}
        for be in ("single", "par"):
            x = [med[i, be, k] / med["final", be, k] for k in terrain]
            cost[be] = {"gm": gm(x), "min": min(x), "max": max(x), "n": len(x)}
        row(i, name, "cpu", cost, {}, "terrain")
    for i, d in ra["items"].items():
        if i != "O17":
            row(i, d["name"], d["kind"], {be: {k: c["all"][k] for k in ("gm", "min", "max", "n")} for be, c in d["cost"].items()}, {})
    for r in out:
        p = ra["items"].get(r["id"], {}).get("precision", {})
        for be, v in p.items():
            r["precision"][be] = {"max": v["max_abs"], "identical": v["bit_identical"], "flips": -v.get("off_ref_net", 0) if v["over_1e-3"] and be == "gpu_f32" else None}
    val = lambda s: float(s.replace(",", ""))
    by = {r["id"]: r for r in out}
    for macro, i, be in (("AblPlain", "L0", "single"), ("AblPlainPar", "L0", "par"), ("AblLut", "O17", "single"), ("AblLutPar", "O17", "par"),
                         ("AblIdwAcc", "O11", "single"), ("AblCoordListsPar", "V1", "par"), ("AblGpuPhasorsDf", "G3", "gpu_df64"), ("AblGpuStripsF", "G24a", "gpu_f32")):
        assert abs(val(m[macro]) / by[i]["cost"][be]["gm"] - 1) < 0.01, (macro, m[macro], by[i]["cost"][be]["gm"])
    with open(DOCS / "data" / "benchmarks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "optimization", "backend", "cost_geometric_mean", "cost_min", "cost_max", "scenes", "crop", "max_abs_dpsi_rad", "bit_identical"])
        for r in out:
            for be, c in r["cost"].items():
                p = r["precision"].get(be if be.startswith("gpu") else "cpu", {})
                w.writerow([r["id"], r["name"], be, f"{c['gm']:.4f}", f"{c['min']:.4f}", f"{c['max']:.4f}", c["n"], 256 if r["note"] else SIZE,
                            p.get("max", ""), p.get("identical", "")])
    return {"rows": out, "machine": m["MachineCpu"], "threads": int(m["MachineThreads"]), "scenes": ra["counts"], "terrain_scenes": len(terrain),
            "nisar_full": {"gpu": m["FullNisarGpu"].replace("~", " "), "size": "{} × {}".format(*re.findall(r"\d+", m["FullNisarSize"]))},
            "gpu_off_ref": ra["gpu_off_ref"]}


def scene(i):
    s = nisar_scene() if i == "nisar" else licsar_scene(i)
    mb = sum((DOCS / "img" / f"{i}_{k}.webp").stat().st_size for k in ("before", "after")) / 1e6
    print(f"{i:18} {s['stats']['residues_before']:>9,} -> {s['stats']['residues_after']:>8,} residues, "
          f"centre {s['centre'][0]:.3f} {s['centre'][1]:.3f}, {mb:.1f} MB", flush=True)
    return s


def main():
    from licsar import benchmark_sites
    args = sys.argv[1:]
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    (DOCS / "img").mkdir(exist_ok=True)
    (DOCS / "data" / "benchmarks.json").write_text(json.dumps(benchmarks(), indent=1))
    (DOCS / "data" / "windows.json").write_text(json.dumps(windows_json()))
    if "--data" in args:
        return
    order = list(benchmark_sites(SIZE)) + ["nisar"]
    path = DOCS / "data" / "scenes.json"
    old = {s["id"]: s for s in json.loads(path.read_text())["scenes"]} if path.exists() else {}
    with ProcessPoolExecutor(6) as ex:
        old |= {s["id"]: s for s in ex.map(scene, args or order)}
    t = timings()
    for s in old.values():
        s["time_ms"] = {be: t[s["id"], be] for be in ("single", "par", "gpu_f32", "gpu_df64") if (s["id"], be) in t}
    rank = {"flat": 0, "mountainous": 1, "nisar": 2}
    scenes = sorted((old[i] for i in order if i in old), key=lambda s: (rank[s["terrain"]], s["name"]))
    path.write_text(json.dumps({"scenes": scenes, "world": world_svg(), "size": SIZE - 2 * E, "levels": LEVELS,
                                "colours": ["#%02x%02x%02x" % tuple(c) for c in colours()]}, indent=1))
    print(f"{len(scenes)} scenes, {sum(f.stat().st_size for f in (DOCS / 'img').iterdir()) / 1e6:.1f} MB of images")


if __name__ == "__main__":
    main()
