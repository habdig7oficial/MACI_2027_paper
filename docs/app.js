// Supplementary page: reads data/scenes.json and data/benchmarks.json (scripts/build_site.py).
const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";

function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in e ? (e[k] = v) : e.setAttribute(k, v);
  e.append(...kids);
  return e;
}
function svg(tag, attrs = {}, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text) e.textContent = text;
  return e;
}
const int = (x) => x.toLocaleString("en-US");
const fix = (x, d) => (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d).replace("-", "−");
const date = (s) => new Date(s + "T00:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
const lat = (x, d = 5) => `${Math.abs(x).toFixed(d)}° ${x < 0 ? "S" : "N"}`;
const lon = (x, d = 5) => `${Math.abs(x).toFixed(d)}° ${x < 0 ? "W" : "E"}`;
const ms = (x) => (x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${x.toFixed(x < 100 ? 1 : 0)} ms`);
function sci(x) {
  const [m, e] = x.toExponential(1).split("e");
  return `${m} × 10${[...String(+e)].map((c) => (c === "-" ? "⁻" : "⁰¹²³⁴⁵⁶⁷⁸⁹"[c])).join("")} rad`;
}

const get = (f) => fetch(f).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${f}: ${r.status}`))));
let DATA, BENCH, WINDOWS, current, shown = "all", token = 0;

// ---- the comparison: `at` is the divider's position in the frame, 0 to 1; the cut in the filtered
// image follows it, also when the image is larger than the frame and scrolled
let at = 0.5;
const view = $("view"), pan = $("pan"), range = $("range");
function place(p = at) {
  at = Math.min(1, Math.max(0, p));
  view.style.setProperty("--at", `${at * 100}%`);
  view.style.setProperty("--cut", `${pan.scrollLeft + at * view.clientWidth}px`);
  range.value = Math.round(at * 100);
  range.setAttribute("aria-valuetext", `${Math.round(at * 100)}% unfiltered`);
}
const full = () => view.classList.contains("full");
range.addEventListener("input", () => place(range.value / 100));
pan.addEventListener("scroll", () => place());
new ResizeObserver(() => { place(); if (lens.on) { drawLens(); placeLens(); } }).observe(view);

function drag(target, start) {
  target.addEventListener("pointerdown", (e) => {
    if (e.button) return;
    const move = start(e);
    if (!move) return;
    target.setPointerCapture(e.pointerId);
    const end = () => { target.removeEventListener("pointermove", move); pan.classList.remove("moving"); };
    target.addEventListener("pointermove", move);
    target.addEventListener("pointerup", end, { once: true });
    target.addEventListener("pointercancel", end, { once: true });
  });
}
const follow = (e) => place((e.clientX - view.getBoundingClientRect().left) / view.clientWidth);
drag($("divider"), () => follow);
drag(pan, (e) => {
  if (!full()) {
    if (lens.on) return null; // the handle still moves the divider
    follow(e);
    return follow;
  }
  if (e.pointerType !== "mouse") return null; // a finger scrolls the image by itself
  const { clientX: x, clientY: y } = e, { scrollLeft: l, scrollTop: t } = pan;
  pan.classList.add("moving");
  return (m) => { pan.scrollLeft = l - (m.clientX - x); pan.scrollTop = t - (m.clientY - y); };
});

function zoom(on) {
  view.classList.toggle("full", on);
  $("fit").setAttribute("aria-pressed", !on);
  $("full").setAttribute("aria-pressed", on);
  const mid = on ? (2038 - view.clientWidth) / 2 : 0;
  pan.scrollLeft = mid;
  pan.scrollTop = mid;
  hint();
  place();
  if (lens.on) middle();
}
function hint() {
  $("hint").textContent = lens.on
    ? "Point at a pixel, or tap it, to see its 11 × 11 neighbours before and after filtering. The outline is the window the filter chose for the centre; each neighbour was filtered with its own window. Of the pixels in the window, the filter averages those whose phase is within the noise range of the centre. Click the image and use the arrow keys to move one pixel at a time (10 with Shift). The round handle still moves the divider."
    : full()
      ? "One image pixel per screen point. Drag the image to move around it, and the handle to compare."
      : "Fitted to the screen, the browser averages neighbouring pixels, which hides part of the noise in both images. “Real pixels” shows it as it is.";
}
$("fit").addEventListener("click", () => zoom(false));
$("full").addEventListener("click", () => zoom(true));

// ---- the filter window of one pixel: data/<scene>_windows.bin has the number of the window that the
// filter averaged at each pixel, data/windows.json the pixels of each window
const lens = { on: false, row: 1019, col: 1019, map: null, scene: null };
const N = 2038;
async function windowMap(s) {
  const r = await fetch(`data/${s.id}_windows.bin`);
  if (!r.ok) throw new Error(r.status);
  return new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
}
async function loadLens() {
  const s = current;
  if (!lens.on || lens.scene === s) return;
  Object.assign(lens, { scene: s, map: null });
  drawLens();
  try {
    WINDOWS ??= await get("data/windows.json");
    const map = await windowMap(s);
    if (lens.scene === s) lens.map = map;
  } catch {
    if (lens.scene === s) { lens.scene = null; $("lenstext").textContent = "The windows could not be loaded. Turn the option off and on to try again."; }
    return;
  }
  if (lens.scene === s) drawLens();
}
const GAP = 24, SIDE = 11, REACH = 5;
function sized(canvas, css) { // canvas in device pixels, drawn in CSS pixels
  const k = Math.max(1, Math.round(devicePixelRatio)), g = canvas.getContext("2d");
  if (canvas.width !== css * k) canvas.width = canvas.height = css * k;
  canvas.style.width = canvas.style.height = `${css}px`;
  g.setTransform(k, 0, 0, k, 0, 0);
  g.imageSmoothingEnabled = false;
  g.fillStyle = "#12081a";
  g.fillRect(0, 0, css, css);
  return g;
}
// the pixels of `img` around the chosen one, those outside the window `w` dimmed (null: no data)
function drawPatch(canvas, img, w, C) {
  const { row, col } = lens, e = REACH, n = SIDE, g = sized(canvas, n * C);
  if (!img) return;
  // only the part inside the image: nothing is shown beyond its edge
  const x0 = Math.max(0, col - e), y0 = Math.max(0, row - e), x1 = Math.min(N, col + e + 1), y1 = Math.min(N, row + e + 1);
  g.drawImage(img, x0, y0, x1 - x0, y1 - y0, (x0 - col + e) * C, (y0 - row + e) * C, (x1 - x0) * C, (y1 - y0) * C);
  if (!w) return;
  const inside = new Set(w.points.map(([x, y]) => (y + e) * n + x + e));
  const has = (x, y) => x >= 0 && y >= 0 && x < n && y < n && inside.has(y * n + x);
  g.fillStyle = "#12081a80";
  g.beginPath();
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    if (!has(x, y)) { g.fillRect(x * C, y * C, C, C); continue; }
    if (!has(x, y - 1)) { g.moveTo(x * C, y * C); g.lineTo((x + 1) * C, y * C); }
    if (!has(x, y + 1)) { g.moveTo(x * C, (y + 1) * C); g.lineTo((x + 1) * C, (y + 1) * C); }
    if (!has(x - 1, y)) { g.moveTo(x * C, y * C); g.lineTo(x * C, (y + 1) * C); }
    if (!has(x + 1, y)) { g.moveTo((x + 1) * C, y * C); g.lineTo((x + 1) * C, (y + 1) * C); }
  }
  g.lineCap = "square";
  for (const [width, colour] of [[5, "#12081a"], [2.5, "#ff7a5c"]]) { g.lineWidth = width; g.strokeStyle = colour; g.stroke(); }
  for (const [width, colour] of [[4, "#12081a"], [2, "#fff"]]) { g.lineWidth = width; g.strokeStyle = colour; g.strokeRect(e * C + 2, e * C + 2, C - 4, C - 4); }
}
function drawLens() {
  const on = lens.on, spot = $("spot");
  $("lens").hidden = spot.hidden = !on;
  if (!on) return;
  const { row, col } = lens;
  spot.style.left = `${(100 * (col - REACH)) / N}%`;
  spot.style.top = `${(100 * (row - REACH)) / N}%`;
  const under = view.clientWidth < 600; // too small for the panel to float beside the pixel
  $("lens").classList.toggle("under", under);
  const C = under ? Math.min(20, Math.floor((view.clientWidth - 38) / 2 / SIDE)) : 16;
  const ready = lens.map && !$("wait").textContent, q = ready ? lens.map[row * N + col] : 255;
  const w = q === 255 ? null : WINDOWS.windows[q], where = `Pixel column ${col + 1}, row ${row + 1}.`;
  drawPatch($("patch"), ready && $("before"), w, C);
  drawPatch($("result"), ready && $("after"), w, C);
  $("lenstext").textContent = !ready ? "Loading the windows of this scene…" : !w ? `${where} It has no data.`
    : `${where} ${q === WINDOWS.omni ? "Window without direction, 5 × 5" : `Directional window at ${+w.angle_deg.toFixed(1)}°`}, ${w.points.length} pixels.`;
}
function placeLens() { // beside the pixel where it fits, otherwise above or below it
  const v = view.getBoundingClientRect(), s = pan.firstElementChild.getBoundingClientRect(), box = $("lens");
  const x = s.left - v.left + ((lens.col + 0.5) / N) * s.width, y = s.top - v.top + ((lens.row + 0.5) / N) * s.height;
  const w = box.offsetWidth, h = box.offsetHeight, clamp = (p, size, room) => Math.max(8, Math.min(room - size - 8, p - size / 2));
  const left = x < v.width / 2, beside = left ? x + GAP + w <= v.width : x - GAP - w >= 0;
  box.style.left = `${beside ? (left ? x + GAP : x - GAP - w) : clamp(x, w, v.width)}px`;
  box.style.top = `${beside ? clamp(y, h, v.height) : y < v.height / 2 ? y + GAP : y - GAP - h}px`;
}
function pick(col, row) {
  const c = Math.max(0, Math.min(N - 1, col)), r = Math.max(0, Math.min(N - 1, row));
  $("lens").classList.remove("away");
  Object.assign(lens, { col: c, row: r });
  drawLens();
  placeLens();
}
function hover(e) {
  if (!lens.on || (e.buttons && e.pointerType === "mouse")) return;
  const s = pan.firstElementChild.getBoundingClientRect();
  pick(Math.floor(((e.clientX - s.left) / s.width) * N), Math.floor(((e.clientY - s.top) / s.height) * N));
}
view.addEventListener("pointermove", hover);
view.addEventListener("pointerdown", hover);
view.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") $("lens").classList.add("away"); });
pan.addEventListener("scroll", () => { if (lens.on) placeLens(); });
pan.addEventListener("keydown", (e) => {
  const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (!lens.on || !d) return;
  e.preventDefault();
  const k = e.shiftKey ? 10 : 1;
  pick(lens.col + k * d[0], lens.row + k * d[1]);
});
function middle() { // the pixel in the middle of the picture as it is shown now
  const s = pan.firstElementChild.clientWidth;
  pick(Math.floor(((pan.scrollLeft + view.clientWidth / 2) / s) * N), Math.floor(((pan.scrollTop + view.clientHeight / 2) / s) * N));
}
$("inspect").addEventListener("click", () => {
  lens.on = !lens.on;
  $("inspect").setAttribute("aria-pressed", lens.on);
  view.classList.toggle("inspect", lens.on);
  if (lens.on) pan.tabIndex = 0; else pan.removeAttribute("tabindex");
  hint();
  if (lens.on) { middle(); loadLens(); } else drawLens();
});

// ---- maps
function world(s) {
  const w = $("world");
  w.replaceChildren(svg("path", { d: DATA.world }));
  for (const o of DATA.scenes) if (o !== s) w.append(svg("circle", { class: "dot", cx: o.centre[1] + 180, cy: 90 - o.centre[0], r: 1.8 }));
  const c = { cx: s.centre[1] + 180, cy: 90 - s.centre[0] };
  w.append(svg("circle", { class: "ring", ...c, r: 10 }), svg("circle", { class: "here", ...c, r: 4 }));
}
function local(s) {
  const { w, h, box: [south, west, north, east] } = s.relief, L = 48, B = 24;
  const X = (x) => L + ((x - west) / (east - west)) * w, Y = (y) => ((north - y) / (north - south)) * h;
  const m = svg("svg", { viewBox: `0 0 ${L + w + 8} ${h + B}`, role: "img", "aria-label": `Shaded relief around ${s.name}, with the crop outlined` });
  m.append(svg("rect", { class: "frame", x: L, y: 0, width: w, height: h }), svg("image", { href: `img/${s.id}_relief.webp`, x: L, y: 0, width: w, height: h }));
  for (let x = Math.ceil(west); x < east; x++) {
    m.append(svg("line", { class: "grid", x1: X(x), x2: X(x), y1: 0, y2: h }));
    if (X(x) > L + 16 && X(x) < L + w - 12) m.append(svg("text", { x: X(x), y: h + 17, "text-anchor": "middle" }, lon(x, 0)));
  }
  for (let y = Math.ceil(south); y < north; y++) {
    m.append(svg("line", { class: "grid", x1: L, x2: L + w, y1: Y(y), y2: Y(y) }));
    if (Y(y) > 10 && Y(y) < h - 4) m.append(svg("text", { x: L - 6, y: Y(y) + 5, "text-anchor": "end" }, lat(y, 0)));
  }
  m.append(svg("polygon", { class: "crop", points: s.corners.map(([a, o]) => `${X(o).toFixed(1)},${Y(a).toFixed(1)}`).join(" ") }));
  $("local").replaceChildren(m);
}

// ---- statistics
function kv(id, rows) {
  $(id).replaceChildren(el("table", { className: "kv" }, el("tbody", {}, ...rows.filter(Boolean).map(([k, v, good]) =>
    el("tr", {}, el("th", { scope: "row" }, k), el("td", { className: good ? "good" : "" }, v))))));
}
function stats(s) {
  const q = s.stats, cut = 100 * (1 - q.residues_after / q.residues_before), nisar = s.id === "nisar";
  $("sum-quality").textContent = `${cut.toFixed(1)}% fewer residues`;
  kv("quality", [
    ["Phase residues", `${int(q.residues_before)} → ${int(q.residues_after)}`],
    ["Reduction of the residues", `${cut.toFixed(1)}%`, true],
    ["Loops with a residue", `${(100 * q.residues_before / q.loops).toFixed(2)}% → ${(100 * q.residues_after / q.loops).toFixed(2)}%`],
    ["Pseudo-coherence", `${q.pseudo_before.toFixed(3)} → ${q.pseudo_after.toFixed(3)}`],
    ["Pixels changed by more than 90°", `${q.changed_pct.toFixed(2)}%`],
    ["Spread of the removed phase (circular standard deviation)", `${q.removed_std_rad.toFixed(3)} rad`],
    ["Mean phase shift", `${fix(q.bias_rad, 4)} rad`],
  ]);
  const terrain = s.terrain === "flat" ? "Flat" : "Mountainous";
  $("sum-scene").textContent = `${terrain}, ${s.extent_km.map((x) => x.toFixed(0)).join(" × ")} km`;
  kv("scene", [
    ["Terrain", terrain],
    s.slope_mean_deg !== null && ["Mean slope", `${s.slope_mean_deg.toFixed(1)}°`],
    ["Elevation, 99.8% of the pixels", `${s.elev_m.map((x) => fix(x, 0)).join(" to ")} m`],
    ["Size on the ground (top edge × left edge)", `${s.extent_km.map((x) => x.toFixed(1)).join(" × ")} km`],
    ["Mean coherence of the product", s.coherence_mean.toFixed(3)],
    ["Pixels with data", `${q.valid_pct.toFixed(2)}%`],
    ["Number of looks given to the filter (L)", String(s.looks)],
  ]);
  $("sum-acq").textContent = `${s.sensor.split(" ")[0]}, ${s.dates.map(date).join(" and ")}`;
  kv("acq", [
    ["Satellite", s.sensor], ["Product", s.product], ["Pass", s.pass[0].toUpperCase() + s.pass.slice(1)],
    ["First image", date(s.dates[0])], ["Second image", date(s.dates[1])], ["Days between them", String(s.days)],
    s.source && ["Source file", el("a", { href: s.source, rel: "noreferrer" }, s.source.split("/").pop())],
  ]);
  const t = s.time_ms, n = BENCH.nisar_full;
  $("sum-speed").textContent = nisar ? `${n.gpu} for the full image` : `${ms(t.gpu_df64)} on the GPU, ${ms(t.par)} on the CPU`;
  kv("speed", nisar ? [[`Full image, ${n.size} pixels, GPU (df64)`, n.gpu]] : [
    ["CPU, one thread (f64)", ms(t.single)], [`CPU, ${BENCH.threads} threads (f64)`, ms(t.par)],
    ["GPU, double precision emulated (df64)", ms(t.gpu_df64)], ["GPU, single precision (f32)", ms(t.gpu_f32)],
  ]);
  $("speednote").textContent = nisar
    ? `Best of 5 runs on an ${BENCH.machine}. It covers the whole image with the library's default settings (adaptive 9 × 9 windows, coherence from the product), not this crop with 11 × 11 windows.`
    : `Median time for the 2048 × 2048 crop on an ${BENCH.machine}, noise table already built.`;
}

function mark() {
  for (const a of $("strip").querySelectorAll("a")) {
    if (a.hash === `#${current.id}`) {
      a.setAttribute("aria-current", "true");
      const s = $("strip"), x = a.offsetLeft - s.offsetLeft; // keep it in sight
      if (x < s.scrollLeft || x + a.offsetWidth > s.scrollLeft + s.clientWidth) s.scrollLeft = x - 40;
    } else a.removeAttribute("aria-current");
  }
}
function show(s) {
  current = s;
  const mine = ++token;
  $("name").textContent = s.name;
  $("sub").textContent = `${s.sensor}, ${s.dates.map(date).join(" and ")}`;
  document.title = `${s.name} | Refined Lee filter: before and after`;
  mark();
  const wait = $("wait"), pair = ["before", "after"].map((k) => $(k));
  wait.textContent = "Loading both images…";
  pair[0].alt = `Unfiltered interferometric phase, ${s.name}`;
  pair[1].alt = `Filtered interferometric phase, ${s.name}`;
  Promise.all(pair.map((im) => { im.src = `img/${s.id}_${im.id}.webp`; return im.decode(); }))
    .then(() => { if (mine === token) { wait.textContent = ""; drawLens(); } })
    .catch(() => { if (mine === token) wait.textContent = "The images could not be loaded. Reload the page to try again."; });
  loadLens();
  world(s);
  local(s);
  $("mapnote").textContent = s.coords === "exact"
    ? "The outline is the crop on the relief of its satellite frame. Corners are the outer edges of the image, exact on the product's WGS 84 grid."
    : "The outline is the crop on the relief of the whole image. This image is in radar geometry, so its position is approximate: computed from the product's geolocation grid at the height of its elevation model.";
  $("coords").replaceChildren(...["Top left", "Top right", "Bottom right", "Bottom left", "Centre"].map((n, i) => {
    const [a, o] = [...s.corners, s.centre][i];
    return el("tr", {}, el("th", { scope: "row" }, n), el("td", {}, lat(a)), el("td", {}, lon(o)));
  }));
  const [a, o] = s.centre;
  $("osm").href = `https://www.openstreetmap.org/?mlat=${a.toFixed(5)}&mlon=${o.toFixed(5)}#map=8/${a.toFixed(5)}/${o.toFixed(5)}`;
  $("copy").textContent = "Copy coordinates";
  stats(s);
}
$("copy").addEventListener("click", async () => {
  const s = current, line = (n, [a, o]) => `${n}: ${a.toFixed(6)}, ${o.toFixed(6)}`;
  const text = [`${s.name} (latitude, longitude, WGS 84${s.coords === "exact" ? "" : ", approximate"})`,
    ...["Top left", "Top right", "Bottom right", "Bottom left"].map((n, i) => line(n, s.corners[i])), line("Centre", s.centre)].join("\n");
  try { await navigator.clipboard.writeText(text); $("copy").textContent = "Copied"; } catch { $("copy").textContent = "Copy failed"; }
});

// ---- scene list
function strip() {
  const list = DATA.scenes.filter((s) => shown === "all" || s.terrain === shown);
  $("strip").replaceChildren(...list.map((s) => el("li", {}, el("a", { href: `#${s.id}` },
    el("img", { loading: "lazy", width: 104, height: 78, alt: "", src: `img/${s.id}_thumb.webp` }), s.name))));
  $("count").textContent = list.length === 1 ? "1 scene" : `${list.length} scenes`;
  return list;
}
$("filters").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  shown = b.dataset.t;
  for (const x of $("filters").children) x.setAttribute("aria-pressed", x === b);
  const list = strip();
  if (list.includes(current)) mark();
  else { history.replaceState(null, "", `#${list[0].id}`); show(list[0]); }
});
const byHash = () => DATA.scenes.find((s) => `#${s.id}` === location.hash);
addEventListener("hashchange", () => { const s = byHash(); if (s && s !== current) show(s); });

// ---- benchmarks
function table(id, kind, cols, prec) {
  const rows = BENCH.rows.filter((r) => r.kind === kind).map((r) => {
    const cells = cols.map(([be, label]) => {
      const c = r.cost[be];
      if (!c) return el("td", { "data-l": label }, "not used");
      const f = (x) => (x >= 100 ? x.toFixed(0) : x.toFixed(2));
      return el("td", { "data-l": label }, el("span", { className: c.gm >= 1.15 ? "big" : "" }, `${f(c.gm)} ×`), el("small", {}, `${f(c.min)} to ${f(c.max)}`));
    });
    const ps = prec.map(([be, label]) => {
      const p = r.precision[be];
      return el("td", { "data-l": label }, !p ? (r.cost[be] || be === "cpu" ? "not measured" : "not used") : p.identical ? "identical" : p.max > 1e-3 ? `${p.max.toFixed(2)} rad *` : sci(p.max));
    });
    return el("tr", {}, el("th", { scope: "row" }, el("span", { className: "id" }, `${r.id} `), r.name + (r.note ? " †" : "")), ...cells, ...ps);
  });
  $(id).replaceChildren(el("thead", {}, el("tr", {}, ...["Removed optimization", ...cols.map((c) => c[1]), ...prec.map((c) => c[1])].map((t) => el("th", { scope: "col" }, t)))), el("tbody", {}, ...rows));
}
function benchmarks() {
  table("cpu", "cpu", [["single", "One thread"], ["par", `${BENCH.threads} threads`]], [["cpu", "Largest change of the output"]]);
  table("gpu", "gpu", [["gpu_f32", "f32"], ["gpu_df64", "df64"]], [["gpu_f32", "Largest change, f32"], ["gpu_df64", "Largest change, df64"]]);
  const g = BENCH.gpu_off_ref.gpu_f32;
  $("benchnotes").append(...[
    `Measured on one ${BENCH.machine} with ${BENCH.scenes.flat} flat and ${BENCH.scenes.mountainous} mountainous Sentinel-1 crops of 2048 × 2048 pixels, the scenes above without NISAR.`,
    `† Measured on ${BENCH.terrain_scenes} Sentinel-1 crops of 256 × 256 pixels, because these versions are hundreds of times slower. The time to build the noise table once is not included.`,
    "The versions take turns, one run each per round, and the final filter runs in every round, so a slow moment of the machine affects them all alike.",
    `* In f32, rounding decides between candidate windows that are almost equally good, and a pixel that switches window can change a lot. With all optimizations, ${(100 * g.centres / g.of).toFixed(3)}% of the pixels differ from the df64 result by more than 0.001 rad.`,
    "Two are regressions on this machine: the f32 GPU filter is faster without G24a, and the CPU filter on all threads is faster without O13, which still helps on one thread.",
    "The costs do not multiply, because the optimizations interact.",
  ].map((t) => el("li", {}, t)));
}

try {
  [DATA, BENCH] = await Promise.all([get("data/scenes.json"), get("data/benchmarks.json")]);
  $("legend").append(...DATA.colours.map((fill, x) => svg("rect", { x, y: 0, width: 1.05, height: 1, fill })));
  strip();
  benchmarks();
  zoom(false);
  show(byHash() ?? DATA.scenes.find((s) => s.id === "alborz") ?? DATA.scenes[0]);
  if (location.hash && !byHash()) $(location.hash.slice(1))?.scrollIntoView();
} catch (e) {
  $("name").textContent = "The data could not be loaded";
  $("sub").textContent = location.protocol === "file:" ? "Open this page through a web server, for example: python3 -m http.server" : e.message;
}
