"use strict";
// Página explicativa: la red entrenada (data.js) corre aquí, hacia adelante y al revés.
const $ = (id) => document.getElementById(id);
const PI = Math.PI, PI3 = PI / 3, DEG = 180 / PI;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const css = (el, v) => getComputedStyle(el).getPropertyValue(v).trim();

// ---- la red: los mismos pesos de model/checkpoints/forward.pt -------------------
const net = (() => {
  const raw = Uint8Array.from(atob(DATA.weights), (c) => c.charCodeAt(0));
  const all = new Float32Array(raw.buffer);
  const layers = [];
  let p = 0;
  for (let l = 0; l + 1 < DATA.sizes.length; l++) {
    const nIn = DATA.sizes[l], nOut = DATA.sizes[l + 1];
    layers.push({ nIn, nOut, W: all.subarray(p, p + nIn * nOut), b: all.subarray(p + nIn * nOut, p + nIn * nOut + nOut) });
    p += nIn * nOut + nOut;
  }
  return layers;
})();
const span = DATA.high.map((h, i) => h - DATA.low[i]);
const D = 6; // índice de δ

function features(x) {
  const f = x.map((v, i) => 2 * (v - DATA.low[i]) / span[i] - 1);
  return Float32Array.from([...f, Math.sin(x[D]), Math.cos(x[D])]);
}

// params (7) -> { y: [dx, dy, dθ], feats, z: salidas lineales, a: activaciones }
function forward(x) {
  let a = features(x);
  const feats = a, zs = [], as = [];
  net.forEach(({ nIn, nOut, W, b }, l) => {
    const z = new Float32Array(nOut);
    for (let i = 0, k = 0; i < nOut; i++) {
      let s = b[i];
      for (let j = 0; j < nIn; j++) s += W[k++] * a[j];
      z[i] = s;
    }
    zs.push(z);
    a = l < net.length - 1 ? z.map((v) => v / (1 + Math.exp(-v))) : z; // SiLU
    as.push(a);
  });
  return { y: Array.from(a, (v, k) => v * DATA.yStd[k] + DATA.yMean[k]), feats, z: zs, a: as };
}

// gradiente respecto a los params, dado dL/dy
function backward(x, run, gy) {
  let g = Float32Array.from(gy, (v, k) => v * DATA.yStd[k]);
  for (let l = net.length - 1; l >= 0; l--) {
    const { nIn, nOut, W } = net[l];
    if (l < net.length - 1) {
      g = g.map((v, i) => {
        const z = run.z[l][i], s = 1 / (1 + Math.exp(-z));
        return v * (s + z * s * (1 - s));
      });
    }
    const h = new Float32Array(nIn);
    for (let i = 0, k = 0; i < nOut; i++) for (let j = 0; j < nIn; j++) h[j] += g[i] * W[k++];
    g = h;
  }
  const out = x.map((_, i) => 2 * g[i] / span[i]);
  out[D] += g[7] * Math.cos(x[D]) - g[8] * Math.sin(x[D]);
  return out;
}

// zona factible del paper: rangos y |O| + |A| <= π/3 (ParamRanges.project)
function project(x) {
  const r = x.map((v, i) => clamp(v, DATA.low[i], DATA.high[i]));
  for (const [o, a] of [[0, 2], [1, 3]]) {
    const room = Math.max(PI3 - r[a], 0);
    r[o] = clamp(r[o], -room, room);
  }
  return r;
}

// ---- escala: las diapositivas se diseñan a 1280x720 y crecen o encogen con la ventana ----
let zoom = 1;
function rescale() {
  zoom = innerWidth > 760 ? clamp(Math.min(innerWidth / 1280, innerHeight / 720), 0.6, 4) : 1;
  document.documentElement.style.setProperty("--zoom", zoom);
}
rescale();
addEventListener("resize", rescale);
// posición del puntero en píxeles propios del elemento (sin la escala)
function local(el, e) {
  const b = el.getBoundingClientRect();
  return [(e.clientX - b.left) * el.clientWidth / b.width, (e.clientY - b.top) * el.clientHeight / b.height];
}

// ---- formato --------------------------------------------------------------------
const fix = (v, d) => { const s = Math.abs(v).toFixed(d); return (v < 0 && +s !== 0 ? "−" : "") + s; };
const cm = (v) => `${fix(v * 100, 1)} cm`;
const deg = (v) => `${fix(v * DEG, 0)}°`;
const thousands = (n) => String(n).replace(/\B(?=(\d{3})+$)/g, "\u00a0");
const PARAMS = [
  { n: "O<sub>o</sub>, doblar a un lado", f: deg },
  { n: "O<sub>e</sub>, arquear", f: deg },
  { n: "A<sub>o</sub>, onda horizontal", f: deg },
  { n: "A<sub>e</sub>, onda vertical", f: deg },
  { n: "1/λ, onda", f: (v) => Math.abs(v) < 0.02 ? "onda infinita" : `${(2 * PI / Math.abs(v)).toFixed(0)} módulos ${v < 0 ? "izq." : "der."}` },
  { n: "ω, velocidad", f: (v) => `${(2 * PI / v).toFixed(1)} s por ciclo` },
  { n: "δ, desfase", f: deg },
];

// ---- portada: serpiente + controles ---------------------------------------------
// Marchas reales de eval/plots/validation.csv, con lo que midió MuJoCo.
const PRESETS = [["De lado", 1], ["Adelante", 0], ["En diagonal", 7], ["Girando", 5]]
  .map(([name, i]) => ({ name, x: DATA.targets[i].params, real: DATA.targets[i].real }));
let gait = [...PRESETS[0].x], real = PRESETS[0].real, run = forward(gait);

$("presets").innerHTML = PRESETS.map((p, i) => `<button type="button" data-i="${i}">${p.name}</button>`).join("");
$("sliders").innerHTML = PARAMS.map((p, i) =>
  `<label for="p${i}"><span>${p.n}</span><output id="o${i}"></output><input id="p${i}" type="range" min="${DATA.low[i]}" max="${DATA.high[i]}" step="0.001"></label>`).join("");

function setGait(x, realDisp = null, note = "") {
  gait = project(x);
  real = realDisp;
  run = forward(gait);
  gait.forEach((v, i) => { $("p" + i).value = v; $("o" + i).textContent = PARAMS[i].f(v); });
  const say = [["adelante", "atrás"], ["a la izquierda", "a la derecha"], ["giro a la izquierda", "giro a la derecha"]];
  $("out").innerHTML = run.y.map((v, k) => {
    const f = k < 2 ? cm : (a) => `${fix(a * DEG, 1)}°`;
    const m = real ? `<span>MuJoCo midió ${f(Math.sign(v) * real[k] || 0)}</span>` : "";
    return `<div><b>${f(Math.abs(v))}</b><span>${say[k][v < 0 ? 1 : 0]} por ciclo, según la red</span>${m}</div>`;
  }).join("");
  $("note").textContent = note || "La forma sale de la ecuación y el avance lo predice la red. Aquí no hay física: la física se simuló antes, en MuJoCo.";
  for (const b of $("presets").children) b.setAttribute("aria-pressed", String(real === PRESETS[b.dataset.i].real));
  drawNet();
}
$("presets").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) { const p = PRESETS[b.dataset.i]; restart(); setGait(p.x, p.real); }
});
$("sliders").addEventListener("input", (e) => {
  const i = +e.target.id.slice(1), x = [...gait];
  x[i] = +e.target.value;
  const p = project(x), o = i === 0 || i === 2 ? 0 : i === 1 || i === 3 ? 1 : -1;
  const cut = o >= 0 && Math.abs(p[o] - x[o]) > 1e-6;
  setGait(x, null, cut ? `Límite del paper: offset y amplitud suman 60° como máximo, así que el offset quedó en ${deg(p[o])}.` : "");
});

// Cinemática: impares doblan en horizontal (yaw), pares en vertical (pitch).
function shape(x, t) {
  const L = DATA.module, pts = [[0, 0, 0]];
  let f = [-1, 0, 0], s = [0, 1, 0], u = [0, 0, 1]; // de la cabeza hacia la cola
  const turn = (a, b, q) => [a.map((v, i) => v * Math.cos(q) + b[i] * Math.sin(q)), b.map((v, i) => v * Math.cos(q) - a[i] * Math.sin(q))];
  for (let n = 1; n <= 16; n++) {
    const q0 = pts[n - 1];
    pts.push(q0.map((v, i) => v + f[i] * L));
    if (n === 16) break;
    const odd = n % 2 === 1, w = n * x[4] + x[5] * t;
    const q = clamp(odd ? x[0] + x[2] * Math.sin(w) : x[1] + x[3] * Math.sin(w + x[6]), -PI3, PI3);
    if (odd) [f, s] = turn(f, s, q); else [f, u] = turn(f, u, q);
  }
  // centro de masa en el origen y rumbo (mitad cola -> mitad cabeza) sobre +x
  const mean = (a, i) => a.reduce((m, p) => m + p[i], 0) / a.length;
  const c = [0, 1].map((i) => mean(pts, i)), h = pts.slice(0, 8), k = pts.slice(9);
  const th = Math.atan2(mean(h, 1) - mean(k, 1), mean(h, 0) - mean(k, 0)), C = Math.cos(th), S = Math.sin(th);
  const flat = pts.map(([a, b, z]) => [C * (a - c[0]) + S * (b - c[1]), -S * (a - c[0]) + C * (b - c[1]), z]);
  // sin física no hay gravedad: se nivela cabeza con cola y se apoya en el piso
  const H = flat.slice(0, 8), T = flat.slice(9), e = Math.atan2(mean(H, 2) - mean(T, 2), mean(H, 0) - mean(T, 0));
  const lev = flat.map(([a, b, z]) => [a * Math.cos(e) + z * Math.sin(e), b, z * Math.cos(e) - a * Math.sin(e)]);
  const z0 = Math.min(...lev.map((p) => p[2])), x0 = mean(lev, 0);
  return lev.map(([a, b, z]) => [a - x0, b, z - z0]);
}

let time = 0, pose = [0, 0, 0], trail = [[0, 0]], playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
function restart() { time = 0; pose = [0, 0, 0]; trail = [[0, 0]]; }

function drawSnake() {
  const cv = $("stage"), r = (devicePixelRatio || 1) * zoom, w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * r)) cv.width = Math.round(w * r);
  if (cv.height !== Math.round(h * r)) cv.height = Math.round(h * r);
  const g = cv.getContext("2d");
  g.setTransform(r, 0, 0, r, 0, 0);
  g.clearRect(0, 0, w, h);
  const k = Math.min(w / 1.45, h / 0.72), cx = w / 2, cy = h * 0.56;
  const at = (x, y, z = 0) => [cx + (x - pose[0]) * k, cy - (y - pose[1]) * k * 0.58 - z * k * 0.85];
  // piso: un punto cada 10 cm
  g.fillStyle = "#c99a00";
  const nx = w / 2 / k + 0.1, ny = h / k;
  for (let a = Math.ceil((pose[0] - nx) * 10); a <= (pose[0] + nx) * 10; a++)
    for (let b = Math.ceil((pose[1] - ny) * 10); b <= (pose[1] + ny) * 10; b++) {
      const [X, Y] = at(a / 10, b / 10);
      g.fillRect(X - 1.5, Y - 1, 3, 2);
    }
  // rastro del centro de masa
  g.strokeStyle = "#fff"; g.lineWidth = 4; g.lineJoin = g.lineCap = "round";
  g.beginPath();
  trail.forEach(([x, y], i) => g[i ? "lineTo" : "moveTo"](...at(x, y)));
  g.lineTo(cx, cy); g.stroke();

  const C = Math.cos(pose[2]), S = Math.sin(pose[2]);
  const pts = shape(gait, time).map(([x, y, z]) => [pose[0] + C * x - S * y, pose[1] + S * x + C * y, z]);
  const th = DATA.module * k * 0.74;
  g.lineCap = "round"; g.lineWidth = th; g.strokeStyle = "#d9a508";
  g.beginPath();
  pts.forEach(([x, y], i) => g[i ? "lineTo" : "moveTo"](at(x, y)[0] + 5, at(x, y)[1] + th * 0.35));
  g.stroke();
  const mods = pts.slice(0, -1).map((p, i) => ({ i, a: at(...p), b: at(...pts[i + 1]), d: p[1] + pts[i + 1][1] - p[2] }))
    .sort((m, n) => n.d - m.d);
  for (const { i, a, b } of mods) {
    const q = (u) => [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
    g.lineCap = "round"; g.lineWidth = th; g.strokeStyle = i % 2 ? "#c4162e" : "#1a1718";
    g.beginPath(); g.moveTo(...q(0.12)); g.lineTo(...q(0.88)); g.stroke();
    g.lineWidth = th * 0.16; g.strokeStyle = i % 2 ? "#f0656f" : "#5d5556";
    g.beginPath(); g.moveTo(q(0.15)[0], q(0.15)[1] - th * 0.26); g.lineTo(q(0.85)[0], q(0.85)[1] - th * 0.26); g.stroke();
    if (i === 0) {
      g.fillStyle = "#fff";
      const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, n = [-(b[1] - a[1]) / l, (b[0] - a[0]) / l];
      for (const s of [-1, 1]) { g.beginPath(); g.arc(q(0.1)[0] + n[0] * s * th * 0.25, q(0.1)[1] + n[1] * s * th * 0.25, th * 0.13, 0, 7); g.fill(); }
    }
  }
}
let last = 0;
function tick(now) {
  const dt = Math.min((now - last) / 1000, 0.05);
  last = now;
  const box = $("stage").getBoundingClientRect();
  if (playing && box.bottom > 0 && box.top < innerHeight) {
    const f = dt * gait[5] / (2 * PI), [dx, dy, dth] = run.y, m = pose[2] + dth * f / 2;
    pose = [pose[0] + (dx * Math.cos(m) - dy * Math.sin(m)) * f, pose[1] + (dx * Math.sin(m) + dy * Math.cos(m)) * f, pose[2] + dth * f];
    time += dt;
    const e = trail[trail.length - 1];
    if (Math.hypot(pose[0] - e[0], pose[1] - e[1]) > 0.01) { trail.push([pose[0], pose[1]]); if (trail.length > 400) trail.shift(); }
  }
  if (box.bottom > 0) drawSnake();
  requestAnimationFrame(tick);
}
const playLabel = () => { $("play").textContent = playing ? "Pausar" : "Reproducir"; };
$("play").onclick = () => { playing = !playing; playLabel(); };
playLabel();

// ---- red por dentro ---------------------------------------------------------------
$("net").innerHTML = `<div id="nin"></div>${[1, 2, 3].map((i) => `<div><canvas id="n${i}" width="16" height="16" role="img" aria-label="Activaciones de la capa ${i}"></canvas><small>Capa ${i}: 256 neuronas</small></div>`).join("")}<div id="nout"></div>`;
function drawNet() {
  const names = ["O<sub>o</sub>", "O<sub>e</sub>", "A<sub>o</sub>", "A<sub>e</sub>", "1/λ", "ω", "δ", "sin δ", "cos δ"];
  $("nin").innerHTML = names.map((n, i) => `<div class="v"><span>${n}</span><span>${fix(run.feats[i], 2)}</span></div>`).join("");
  $("nout").innerHTML = [["Adelante", cm(run.y[0])], ["Izquierda", cm(run.y[1])], ["Giro", `${fix(run.y[2] * DEG, 1)}°`]]
    .map(([a, b]) => `<div class="v o"><span>${a}</span><span>${b}</span></div>`).join("");
  for (let l = 0; l < 3; l++) {
    const g = $("n" + (l + 1)).getContext("2d"), im = g.createImageData(16, 16), a = run.a[l];
    const top = [...a].sort((p, q) => q - p)[7] || 1; // ignora los pocos valores extremos
    a.forEach((v, i) => im.data.set([215, 38, 61, 255 * clamp(v / top, 0, 1)], i * 4));
    g.putImageData(im, 0, 0);
  }
}

// ---- ayudas para SVG ----------------------------------------------------------------
const svgs = [];
function chart(id, draw) {
  const el = $(id), go = () => { const w = el.clientWidth, h = el.clientHeight; if (w && h) el.innerHTML = draw(w, h); };
  new ResizeObserver(go).observe(el);
  svgs.push(go);
  return go;
}
const line = (x1, y1, x2, y2, c = "var(--line)", w = 1, more = "") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="${w}" ${more}/>`;
const text = (x, y, s, a = "middle", more = "") => `<text x="${x}" y="${y}" text-anchor="${a}" ${more}>${s}</text>`;
const dot = (x, y, r, c, more = "") => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" ${more}/>`;
function tip(e, s) {
  const t = $("tip");
  t.hidden = !s;
  if (!s) return;
  t.textContent = s;
  t.style.left = clamp(e.clientX + 14, 8, innerWidth - t.offsetWidth - 8) + "px";
  t.style.top = clamp(e.clientY - t.offsetHeight - 12, 8, innerHeight) + "px";
}
// tooltip del punto más cercano; pts() devuelve [{x, y, s}] en píxeles del svg
function hover(id, pts, max = 30) {
  const el = $(id);
  el.addEventListener("pointermove", (e) => {
    const [x, y] = local(el, e);
    let best = null, d = max;
    for (const p of pts()) { const q = Math.hypot(p.x - x, p.y - y); if (q < d) { d = q; best = p; } }
    tip(e, best && best.s);
  });
  el.addEventListener("pointerleave", (e) => tip(e, ""));
}

// ---- límite |O| + |A| <= 60° -----------------------------------------------------------
let triMap;
const drawTri = chart("tri", (w, h) => {
  const k = Math.min((w - 20) / 180, (h - 40) / 90), X = (o) => w / 2 + o * k, Y = (a) => h - 26 - a * k;
  triMap = (x, y) => [clamp(Math.round((x - w / 2) / k), -85, 85), clamp(Math.round((h - 26 - y) / k), 0, 85)];
  const A = +$("ta").value, O = +$("to").value, pa = Math.min(A, 60), po = clamp(O, pa - 60, 60 - pa), out = pa !== A || po !== O;
  $("tav").textContent = A + "°"; $("tov").textContent = fix(O, 0) + "°";
  $("trit").textContent = out ? `Pediste offset ${fix(O, 0)}° y amplitud ${A}°. Queda en ${fix(po, 0)}° y ${pa}°.` : "Dentro del límite: la marcha se usa tal cual.";
  return `<polygon points="${X(-60)},${Y(0)} ${X(60)},${Y(0)} ${X(0)},${Y(60)}" fill="var(--gold)"/>`
    + line(X(-90), Y(0), X(90), Y(0)) + [-60, 0, 60].map((v) => text(X(v), h - 8, `O = ${fix(v, 0)}°`)).join("")
    + text(X(0), Y(60) - 9, "A = 60°") + text(X(0), Y(18), "permitido", "middle", `style="fill:#1a1718;font-weight:700"`)
    + (out ? line(X(O), Y(A), X(po), Y(pa), "var(--ink)", 2, `stroke-dasharray="4 4"`) + `<circle cx="${X(O)}" cy="${Y(A)}" r="7" fill="none" stroke="var(--ink)" stroke-width="2"/>` : "")
    + dot(X(po), Y(pa), 8, "#c4162e", `stroke="#fff" stroke-width="2"`);
});
$("ta").oninput = $("to").oninput = drawTri;
$("tri").addEventListener("pointerdown", (e) => {
  const [o, a] = triMap(...local($("tri"), e));
  $("to").value = o; $("ta").value = a; drawTri();
});

// ---- descarte de marchas ---------------------------------------------------------------
{
  const c = DATA.cascade, label = {
    "auto-colisión": "Autocolisión", "no repetible": "No repetible", "en el aire": "Mucho en el aire",
    "contacto propio": "Se toca a sí misma", "rumbo mal definido": "Rumbo indefinido", "servo no sigue": "El servo no sigue", inestable: "Inestable",
  };
  const rows = Object.entries(c.reasons).sort((a, b) => b[1] - a[1]).map(([k, v]) => [label[k] || k, v, k === "auto-colisión" ? "paper" : ""]);
  $("casc").innerHTML = [["Quedaron", c.kept, "kept"], ...rows].map(([n, v, k]) =>
    `<div class="row ${k}"><span>${n}</span><i style="width:${100 * v / c.kept}%"></i><span>${thousands(v)}</span></div>`).join("");
}

// ---- loss y paridad ------------------------------------------------------------------------
{
  const L = DATA.loss, best = L.reduce((a, b) => (b[2] < a[2] ? b : a));
  let X, Y;
  chart("loss", (w, h) => {
    const l = 40, r = 84, lo = Math.log(0.02), hi = Math.log(0.5);
    X = (e) => l + (e - 1) / (L.length - 1) * (w - l - r);
    Y = (v) => 10 + (hi - Math.log(v)) / (hi - lo) * (h - 48);
    const path = (k, c) => `<path d="M${L.map((e) => `${X(e[0]).toFixed(1)} ${Y(e[k]).toFixed(1)}`).join("L")}" fill="none" stroke="${c}" stroke-width="2"/>`;
    const end = L[L.length - 1];
    return [0.02, 0.05, 0.1, 0.2, 0.5].map((v) => line(l, Y(v), w - r, Y(v)) + text(l - 6, Y(v) + 4, v, "end")).join("")
      + [1, 50, 100, 150].map((e) => text(X(e), h - 20, e)).join("") + text(X(75), h - 3, "época")
      + line(X(best[0]), 10, X(best[0]), h - 38, "var(--soft)", 1, `stroke-dasharray="4 4"`) + text(X(best[0]) - 6, 24, "época " + best[0], "end")
      + path(1, "var(--blue)") + path(2, "var(--red)") + dot(X(best[0]), Y(best[2]), 5, "var(--red)", `stroke="var(--bg)" stroke-width="2"`)
      + text(w - r + 6, Y(end[2]) + 4, "validación", "start") + text(w - r + 6, Y(end[1]) + 4, "entrenam.", "start") + `<line id="lc" y1="10" y2="${h - 38}" stroke="var(--ink)" visibility="hidden"/>`;
  });
  $("loss").addEventListener("pointermove", (e) => {
    const [x] = local($("loss"), e);
    const p = L[clamp(Math.round((x - X(1)) / (X(2) - X(1))), 0, L.length - 1)], c = $("lc");
    c.setAttribute("x1", X(p[0])); c.setAttribute("x2", X(p[0])); c.setAttribute("visibility", "visible");
    tip(e, `Época ${p[0]}\nentrenamiento ${p[1].toFixed(3)}\nvalidación ${p[2].toFixed(3)}`);
  });
  $("loss").addEventListener("pointerleave", (e) => { $("lc").setAttribute("visibility", "hidden"); tip(e, ""); });
  $("losst").innerHTML = `<table><thead><tr><th>Época</th><th>Entrenamiento</th><th>Validación</th></tr></thead>${L.filter((e) => e[0] === 1 || e[0] % 25 === 0 || e === best).map((e) => `<tr><td>${e[0]}</td><td>${e[1].toFixed(3)}</td><td>${e[2].toFixed(3)}</td></tr>`).join("")}</table>`;
}
{
  const K = [["Adelante", 0.5, "el avance"], ["De lado", 0.8, "el movimiento lateral"], ["Giro", 2, "el giro"]];
  let k = 1, pts = [];
  const draw = chart("par", (w, h) => {
    const m = K[k][1], l = 46, b = 38, X = (v) => l + (v + m) / (2 * m) * (w - l - 8), Y = (v) => 8 + (m - v) / (2 * m) * (h - b - 8);
    const f = k < 2 ? (v) => fix(v * 100, 0) + " cm" : deg;
    const inside = DATA.parity.filter(([a, p]) => Math.abs(a[k]) <= m && Math.abs(p[k]) <= m);
    pts = inside.map(([a, p]) => ({ x: X(a[k]), y: Y(p[k]), s: `MuJoCo ${f(a[k])}\nred ${f(p[k])}` }));
    const out = DATA.parity.length - inside.length;
    return [-m, 0, m].map((v) => line(l, Y(v), w - 8, Y(v)) + text(l - 6, Y(v) + 4, f(v).replace(" cm", ""), "end") + text(X(v), h - 20, f(v), v === m ? "end" : "middle")).join("")
      + line(X(-m), Y(-m), X(m), Y(m), "var(--soft)", 1, `stroke-dasharray="4 4"`)
      + pts.map((p) => dot(p.x.toFixed(1), p.y.toFixed(1), 3.5, "var(--red)", `fill-opacity=".45"`)).join("")
      + text(l + 6, 20, "predijo la red", "start") + text((l + w) / 2, h - 3, `midió MuJoCo${out ? ` (${out} fuera de la escala)` : ""}`);
  });
  hover("par", () => pts, 16);
  const pick = (i) => {
    k = i;
    $("parh").textContent = `Explica el ${Math.round(DATA.r2[k] * 100)} % de la variación en ${K[k][2]}`;
    $("parb").innerHTML = K.map((q, j) => `<button type="button" data-k="${j}" aria-pressed="${j === k}">${q[0]}</button>`).join("");
    draw();
  };
  $("parb").onclick = (e) => { const b = e.target.closest("button"); if (b) { pick(+b.dataset.k); $("parb").children[k].focus(); } };
  pick(1);
}

// ---- plano (dx, dy) compartido por la inversión y los resultados -----------------------------
function plane(w, h, m, step) {
  const s = Math.min(w, h) - 34, x0 = (w - s) / 2, X = (v) => x0 + (v + m) / (2 * m) * s, Y = (v) => 4 + (m - v) / (2 * m) * s;
  let g = "";
  for (let i = -Math.floor(m / step); i <= m / step; i++) {
    const v = i * step, c = i ? "var(--line)" : "var(--soft)";
    g += line(X(v), Y(m), X(v), Y(-m), c) + line(X(-m), Y(v), X(m), Y(v), c);
  }
  g += text(X(m) - 2, Y(0) - 6, "adelante", "end") + text(X(0) + 6, Y(m) + 14, "izquierda", "start") + text(X(0), Y(-m) + 20, `cada cuadro, ${step * 100} cm por ciclo`);
  return { X, Y, g, inv: (px, py) => [(px - x0) / s * 2 * m - m, m - (py - 4) / s * 2 * m] };
}

// ---- inversión: descenso de gradiente sobre la entrada (model/invert.py) -----------------------
{
  const N = 16, STEPS = DATA.invert.steps, LR = DATA.invert.lr, WT = DATA.invert.weight_dtheta;
  let P, starts = [], best = null, step = 0, job = 0;
  const target = () => [$("ix").value / 100, $("iy").value / 100, $("it").value / DEG];
  const rnd = (a, b) => a + Math.random() * (b - a);
  const sample = () => {
    const x = DATA.low.map((l, i) => rnd(l, DATA.high[i])), turn = Math.random() < 0.5;
    x[0] = turn ? rnd(-1, 1) * (PI3 - x[2]) : 0;
    x[1] = turn ? rnd(-1, 1) * (PI3 - x[3]) * 0.3 : 0;
    return project(x);
  };
  const draw = chart("inv", (w, h) => {
    P = plane(w, h, 0.4, 0.1);
    const t = target(), { X, Y } = P;
    return P.g + `<defs><clipPath id="ic"><rect x="${X(-0.4)}" y="${Y(0.4)}" width="${X(0.4) - X(-0.4)}" height="${X(0.4) - X(-0.4)}"/></clipPath></defs><g clip-path="url(#ic)">`
      + starts.map((s) => `<polyline points="${s.path.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ")}" fill="none" stroke="var(--red)" stroke-opacity=".55" stroke-width="2"/>`).join("")
      + starts.map((s) => { const p = s.path[s.path.length - 1]; return dot(X(p[0]), Y(p[1]), 5, "var(--red)", `stroke="var(--bg)" stroke-width="2"`); }).join("")
      + `</g><circle cx="${X(t[0])}" cy="${Y(t[1])}" r="12" fill="none" stroke="var(--ink)" stroke-width="3"/>`;
  });
  function labels() {
    $("ixv").textContent = $("ix").value.replace("-", "−") + " cm"; $("iyv").textContent = $("iy").value.replace("-", "−") + " cm"; $("itv").textContent = $("it").value.replace("-", "−") + "°";
  }
  function reset() { job++; starts = []; best = null; $("use").disabled = true; $("run").disabled = false; $("invr").innerHTML = ""; labels(); draw(); }
  function advance(s, t, i) {
    const r = forward(s.x), e = r.y.map((v, k) => v - t[k]), g = backward(s.x, r, [2 * e[0], 2 * e[1], 2 * WT * e[2]]);
    s.loss = e[0] ** 2 + e[1] ** 2 + WT * e[2] ** 2;
    s.y = r.y;
    if (i % 4 === 0 || i >= STEPS) s.path.push([r.y[0], r.y[1]]);
    if (i >= STEPS) return;
    s.x = s.x.map((v, k) => { // Adam; el gradiente se escala por el ancho del rango, como en el repo
      const q = g[k] * span[k];
      s.m[k] = 0.9 * s.m[k] + 0.1 * q; s.v[k] = 0.999 * s.v[k] + 0.001 * q * q;
      return v - LR * (s.m[k] / (1 - 0.9 ** (i + 1))) / (Math.sqrt(s.v[k] / (1 - 0.999 ** (i + 1))) + 1e-8);
    });
    s.x[D] -= 2 * PI * Math.round(s.x[D] / (2 * PI));
    s.x = project(s.x);
  }
  function search() {
    reset();
    const id = job, t = target();
    starts = Array.from({ length: N }, () => ({ x: sample(), m: Array(7).fill(0), v: Array(7).fill(0), path: [] }));
    step = 0;
    $("run").disabled = true;
    const loop = () => {
      if (id !== job) return;
      const t0 = performance.now();
      do { for (const s of starts) advance(s, t, step); step++; } while (step <= STEPS && performance.now() - t0 < 24 && step % 5);
      draw();
      if (step <= STEPS) { $("invr").innerHTML = `<p>Paso ${step} de ${STEPS}</p>`; requestAnimationFrame(loop); return; }
      best = starts.reduce((a, b) => (b.loss < a.loss ? b : a));
      $("run").disabled = $("use").disabled = false;
      $("invr").innerHTML = `<p>Para esta marcha la red predice <b>${cm(best.y[0])}</b> adelante, <b>${cm(best.y[1])}</b> a la izquierda y <b>${fix(best.y[2] * DEG, 1)}°</b> de giro.</p><table>${best.x.map((v, i) => `<tr><td>${PARAMS[i].n}</td><td>${PARAMS[i].f(v)}</td></tr>`).join("")}</table>`;
    };
    loop();
  }
  for (const i of ["ix", "iy", "it"]) $(i).addEventListener("input", reset);
  $("inv").addEventListener("click", (e) => {
    const [x, y] = P.inv(...local($("inv"), e));
    $("ix").value = Math.round(x * 100); $("iy").value = Math.round(y * 100);
    search();
  });
  $("run").onclick = search;
  $("use").onclick = () => { restart(); setGait(best.x, null, "Marcha encontrada con backprop. MuJoCo todavía no la ha verificado."); show(0); };
  labels();
  // arranca sola la primera vez que se ve
  const seen = new IntersectionObserver((e) => { if (e[0].isIntersecting) { seen.disconnect(); if (!job) search(); } }, { threshold: 0.4 });
  seen.observe($("inv"));
}

// ---- 40 objetivos ----------------------------------------------------------------------------
{
  let pts = [];
  chart("res", (w, h) => {
    const { X, Y, g } = plane(w, h, 0.55, 0.1);
    pts = DATA.targets.map(({ target: t, real: r }) => ({ x: X(r[0]), y: Y(r[1]), s: `pedido ${cm(t[0])}, ${cm(t[1])}\nresultado ${cm(r[0])}, ${cm(r[1])}\nerror ${cm(Math.hypot(r[0] - t[0], r[1] - t[1]))}` }));
    return g + DATA.targets.map(({ target: t, real: r }) => line(X(t[0]), Y(t[1]), X(r[0]), Y(r[1]), "var(--ink)", 2)
      + dot(X(t[0]), Y(t[1]), 4.5, "var(--blue)", `stroke="var(--bg)"`) + dot(X(r[0]), Y(r[1]), 4.5, "var(--red)", `stroke="var(--bg)"`)).join("");
  });
  hover("res", () => pts);
}

// ---- diapositivas -----------------------------------------------------------------------------
const slides = [...$("deck").children];
let slide = -1;
function show(i) {
  i = clamp(i, 0, slides.length - 1);
  if (i === slide) return;
  slide = i;
  slides.forEach((s, j) => s.classList.toggle("on", j === i));
  slides[i].scrollTop = 0;
  $("tip").hidden = true;
  $("nav").className = slides[i].className.replace("big", ""); // toma los colores de la diapositiva
  $("count").textContent = `${i + 1} / ${slides.length}`;
  $("prev").disabled = i === 0;
  $("next").disabled = i === slides.length - 1;
  history.replaceState(null, "", "#" + (i + 1));
}
const fromHash = () => show((parseInt(location.hash.slice(1)) || 1) - 1);
$("prev").onclick = () => show(slide - 1);
$("next").onclick = () => show(slide + 1);
addEventListener("hashchange", fromHash);
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const on = e.target, range = on.matches?.("input"), press = on.matches?.("button, summary");
  let to = null;
  if (e.key === "PageDown") to = slide + 1;
  else if (e.key === "PageUp") to = slide - 1;
  else if (e.key.toLowerCase() === "f") {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen?.().catch(() => {});
  } else if (range) return; // con Tab sobre un control, las flechas lo mueven
  else if (e.key === "ArrowRight") to = slide + 1;
  else if (e.key === "ArrowLeft") to = slide - 1;
  else if (e.key === " " && !press) to = slide + (e.shiftKey ? -1 : 1);
  else if (e.key === "Home") to = 0;
  else if (e.key === "End") to = slides.length - 1;
  if (to !== null) { e.preventDefault(); show(to); }
});
// tras usar un control con el ratón se suelta el foco: las flechas vuelven a pasar diapositivas
const release = () => setTimeout(() => document.activeElement?.blur());
addEventListener("pointerup", (e) => { if (e.target.matches?.("input")) release(); });
addEventListener("click", (e) => { if (e.detail) release(); });

setGait(gait, real);
fromHash();
requestAnimationFrame(tick);
