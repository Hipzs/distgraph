const $ = s => document.querySelector(s);
const canvas = $("#canvas"), layer = $("#nodes"), wires = $("#wire-layer");
const SVG = "http://www.w3.org/2000/svg";

let graph, blocks, results = {}, python = "", selected = null, mode = "y";
let view = { x: 0, y: 0, k: 1 }, asked = {}, draws = { n: 1000, seed: "" };
let past = [], future = [], snapshot = "";
let evalTimer, saveTimer, evalRun = 0;

// --- petits outils ---------------------------------------------------------
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props))
    k in e && k !== "list" ? e[k] = v : e.setAttribute(k, v);
  e.append(...kids);
  return e;
}
function svg(tag, attrs = {}, text) {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
const fmt = (x, d = 4) => x == null ? "—"
  : x !== 0 && (Math.abs(x) >= 1e7 || Math.abs(x) < 1e-4)
    ? x.toExponential(2).replace(".", ",")
    : x.toLocaleString("fr-FR", { maximumSignificantDigits: Math.max(d, String(Math.trunc(Math.abs(x))).length) });
const pct = p => p > 0 && p < 1e-4 ? "< 0,01 %" : p < 1 && p > 0.9999 ? "> 99,99 %"
  : (100 * p).toLocaleString("fr-FR", { maximumFractionDigits: 2 }) + " %";
const mean = r => !r.complex ? fmt(r.mean)
  : `${fmt(r.mean[0], 3)} ${r.mean[1] < 0 ? "−" : "+"} ${fmt(Math.abs(r.mean[1]), 3)} i`;
const node = id => graph.nodes.find(n => n.id === id);
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error);
  return data;
}
function status(text, bad = false) { $("#status").textContent = text; $("#status").className = bad ? "bad" : ""; }

// --- modifications, historique, enregistrement -------------------------------
function changed({ redraw = true, compute = true } = {}) {
  const now = JSON.stringify(graph);
  if (now === snapshot) return;
  past.push(snapshot); if (past.length > 200) past.shift();
  future = []; snapshot = now;
  after(redraw, compute);
}
function after(redraw, compute) {
  if (redraw) render();
  if (compute) schedule();
  $("#undo").disabled = !past.length; $("#redo").disabled = !future.length;
  $("#empty").hidden = graph.nodes.length > 0;
  clearTimeout(saveTimer);
  status("Modifications en cours…");
  saveTimer = setTimeout(save, 500);
}
async function save() {
  const sent = snapshot;
  try {
    await post("/api/save", { graph: JSON.parse(sent) });
    if (sent === snapshot) status("Enregistré");
  } catch (e) { status(e instanceof TypeError ? "Serveur arrêté : non enregistré" : e.message, true); }
}
function travel(from, to) {
  if (!from.length) return;
  to.push(snapshot); snapshot = from.pop(); graph = JSON.parse(snapshot);
  if (!node(selected)) selected = null;
  after(true, true);
}
function schedule() {
  document.querySelectorAll(".result, #inspector").forEach(e => e.classList.add("stale"));
  clearTimeout(evalTimer); evalTimer = setTimeout(compute, 150);
}
async function compute() {
  const run = ++evalRun, x = asked[selected];
  const query = selected && x !== undefined && x !== "" ? { node: selected, x: +x } : null;
  try {
    const r = await post("/api/evaluate", { graph, query });
    if (run !== evalRun) return;
    ({ results, python } = r);
    graph.nodes.forEach(showResult); inspect();
  } catch (e) {
    if (run === evalRun) status(e instanceof TypeError ? "Serveur arrêté : relance distgraph" : e.message, true);
  }
}

// --- graphe ----------------------------------------------------------------
function add(type) {
  const b = blocks[type], r = canvas.getBoundingClientRect();
  const id = "n" + (1 + Math.max(0, ...graph.nodes.map(n => +n.id.slice(1) || 0)));
  let name = b.label, i = 2;
  while (graph.nodes.some(n => n.name === name)) name = `${b.label} ${i++}`;
  let x = (r.width / 2 - view.x) / view.k - 110, y = (r.height / 2 - view.y) / view.k - 90;
  while (graph.nodes.some(n => Math.abs(n.x - x) < 24 && Math.abs(n.y - y) < 24)) { x += 32; y += 32; }
  graph.nodes.push({ id, type, name, x: Math.round(x), y: Math.round(y),
    params: Object.fromEntries(b.params.map(p => [p.name, p.default])) });
  selected = id; changed();
}
function remove(id) {
  graph.nodes = graph.nodes.filter(n => n.id !== id);
  graph.edges = graph.edges.filter(e => e.from !== id && e.to !== id);
  if (selected === id) selected = null;
  changed(); inspect();
}
function reaches(from, to) {
  if (from === to) return true;
  return graph.edges.some(e => e.from === from && reaches(e.to, to));
}
function connect(from, to, port) {
  if (reaches(to, from)) {
    status("Impossible : cela créerait une boucle.", true);
    return setTimeout(() => $("#status").textContent.startsWith("Impossible") && status(""), 4000);
  }
  if (!blocks[node(to).type].variadic) graph.edges = graph.edges.filter(e => e.to !== to || e.port !== port);
  graph.edges.push({ from, to, port });
  changed();
}
function select(id) {
  selected = id;
  document.querySelectorAll(".node").forEach(e => e.classList.toggle("selected", e.dataset.id === id));
  inspect();
}

function render() {
  const active = document.activeElement?.dataset?.key;
  layer.replaceChildren(...graph.nodes.map(renderNode));
  graph.nodes.forEach(showResult);
  drawWires(); inspect();
  if (active) document.querySelector(`[data-key="${CSS.escape(active)}"]`)?.focus();
}
function renderNode(n) {
  const b = blocks[n.type];
  const name = el("input", { className: "name", value: n.name, title: "Renommer", "aria-label": "Nom du bloc" });
  name.dataset.key = n.id + ":name";
  name.onchange = () => { n.name = name.value.trim() || b.label; name.value = n.name; changed({ redraw: false }); };
  const close = el("button", { className: "remove", title: "Supprimer (Suppr)", "aria-label": "Supprimer " + n.name }, "×");
  close.onclick = () => remove(n.id);
  const box = el("div", { className: "node" + (n.id === selected ? " selected" : "") },
    el("div", { className: "head" }, name, close), el("div", { className: "kind", title: b.help }, b.label));
  box.dataset.id = n.id;
  box.style.left = n.x + "px"; box.style.top = n.y + "px";
  b.inputs.forEach((label, port) => {
    const p = el("button", { className: "port in", "aria-label": `Entrée ${label} de ${n.name}` });
    p.dataset.port = port;
    box.append(el("div", { className: "port-row" }, p, label));
  });
  const out = el("button", { className: "port out", "aria-label": "Sortie de " + n.name });
  box.append(out);
  for (const p of b.params) {
    if (p.name === "k" && n.type === "repeat" && !/^(kth|sum_)/.test(n.params.agg)) continue;
    const v = n.params[p.name] ?? p.default;
    let input;
    if (p.kind === "choice") {
      input = el("select", {}, ...p.choices.map(([k, l]) => el("option", { value: k }, l)));
      input.value = v;
    } else input = el("input", { value: v, ...(p.kind === "text" ? {} : { type: "number", step: p.kind === "int" ? 1 : "any" }) });
    input.dataset.key = n.id + ":" + p.name;
    const update = redraw => {
      n.params[p.name] = input.type === "number" && input.value !== "" ? +input.value : input.value;
      changed({ redraw });
    };
    if (p.kind === "choice") input.onchange = () => update(true); else input.oninput = () => update(false);
    box.append(el("label", { className: "param" + (p.kind === "text" || p.name === "agg" || n.type === "apply" ? " wide" : "") }, el("span", {}, p.label), input));
  }
  box.append(el("div", { className: "result" }));
  return box;
}
function showResult(n) {
  const box = layer.querySelector(`[data-id="${n.id}"] .result`), r = results[n.id];
  if (!box) return;
  box.classList.remove("stale");
  if (!r) return box.replaceChildren();
  if (r.error) return box.replaceChildren(el("div", { className: "error" }, r.error));
  box.replaceChildren(sparkline(r.plot),
    el("div", { className: "mean" }, el("span", {}, "moyenne ", el("b", {}, mean(r))), el("span", {}, r.exact ? "exact" : "simulé")));
}

const portAt = (id, sel) => {
  const p = layer.querySelector(`[data-id="${id}"] ${sel}`).getBoundingClientRect(), c = canvas.getBoundingClientRect();
  return [p.x + p.width / 2 - c.x, p.y + p.height / 2 - c.y];
};
const curve = ([x1, y1], [x2, y2]) => {
  const d = Math.max(40 * view.k, Math.abs(x2 - x1) / 2);
  return `M${x1},${y1}C${x1 + d},${y1} ${x2 - d},${y2} ${x2},${y2}`;
};
function drawWires() {
  wires.replaceChildren(...graph.edges.map(e => {
    const d = curve(portAt(e.from, ".out"), portAt(e.to, `[data-port="${e.port}"]`));
    const hit = svg("path", { d, class: "wire-hit" }), g = svg("g");
    hit.append(svg("title", {}, "Cliquer pour débrancher"));
    hit.addEventListener("click", () => { graph.edges.splice(graph.edges.indexOf(e), 1); changed(); });
    g.append(hit, svg("path", { d, class: "wire" }));
    return g;
  }));
}
function applyView() {
  layer.style.transform = `translate(${view.x}px,${view.y}px) scale(${view.k})`;
  drawWires();
}
function fit() {
  const boxes = [...layer.children].map(e => [e.offsetLeft, e.offsetTop, e.offsetLeft + e.offsetWidth, e.offsetTop + e.offsetHeight]);
  if (!boxes.length) { view = { x: 0, y: 0, k: 1 }; return applyView(); }
  const [x0, y0] = [0, 1].map(i => Math.min(...boxes.map(b => b[i])));
  const [x1, y1] = [2, 3].map(i => Math.max(...boxes.map(b => b[i])));
  const { width: w, height: h } = canvas.getBoundingClientRect();
  const k = Math.max(0.2, Math.min(1, (w - 60) / (x1 - x0), (h - 60) / (y1 - y0)));
  view = { k, x: (w - (x1 + x0) * k) / 2, y: (h - (y1 + y0) * k) / 2 };
  applyView();
}

// --- souris et clavier -------------------------------------------------------
function drag(e, move, end) {
  const id = e.pointerId;
  const onMove = ev => ev.pointerId === id && move(ev);
  const stop = ev => {
    if (ev.pointerId !== id) return;
    removeEventListener("pointermove", onMove); removeEventListener("pointerup", stop); removeEventListener("pointercancel", stop);
    end?.(ev);
  };
  addEventListener("pointermove", onMove); addEventListener("pointerup", stop); addEventListener("pointercancel", stop);
}
canvas.addEventListener("pointerdown", e => {
  if (e.button || e.target.closest(".wire-hit")) return;
  const box = e.target.closest(".node"), port = e.target.closest(".port");
  if (port) return wire(e, box.dataset.id, port);
  if (box) {
    if (selected !== box.dataset.id) select(box.dataset.id);
    if (e.target.closest("input, select, button")) return;
    e.preventDefault(); document.activeElement?.blur();
    const n = node(box.dataset.id), start = [e.clientX, e.clientY, n.x, n.y];
    return drag(e, ev => {
      n.x = Math.round(start[2] + (ev.clientX - start[0]) / view.k); n.y = Math.round(start[3] + (ev.clientY - start[1]) / view.k);
      box.style.left = n.x + "px"; box.style.top = n.y + "px"; drawWires();
    }, () => changed({ redraw: false, compute: false }));
  }
  document.activeElement?.blur();
  const start = [e.clientX - view.x, e.clientY - view.y]; let moved = false;
  canvas.classList.add("panning");
  drag(e, ev => { moved = true; view.x = ev.clientX - start[0]; view.y = ev.clientY - start[1]; applyView(); },
    () => { canvas.classList.remove("panning"); if (!moved) select(null); });
});
function wire(e, id, port) {
  e.preventDefault();
  const out = port.classList.contains("out"), c = canvas.getBoundingClientRect();
  const here = portAt(id, out ? ".out" : `[data-port="${port.dataset.port}"]`);
  const ghost = svg("path", { class: "wire" }); wires.append(ghost);
  // On peut lâcher n'importe où sur le bloc : l'entrée libre la plus logique est prise.
  const find = ev => {
    const t = document.elementFromPoint(ev.clientX, ev.clientY), box = t?.closest(".node");
    if (!box || box.dataset.id === id) return null;
    if (!out) return box.querySelector(".out");
    const exact = t.closest(".port.in"); if (exact) return exact;
    const ins = [...box.querySelectorAll(".port.in")];
    return ins.find(p => !graph.edges.some(g => g.to === box.dataset.id && g.port === +p.dataset.port)) ?? ins[0] ?? null;
  };
  let target = null;
  drag(e, ev => {
    const p = [ev.clientX - c.x, ev.clientY - c.y];
    ghost.setAttribute("d", out ? curve(here, p) : curve(p, here));
    target?.classList.remove("target"); target = find(ev); target?.classList.add("target");
  }, ev => {
    ghost.remove(); target?.classList.remove("target");
    if (ev.type === "pointercancel" || !(target = find(ev))) return;
    const other = target.closest(".node").dataset.id;
    out ? connect(id, other, +target.dataset.port) : connect(other, id, +port.dataset.port);
  });
}
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  if (e.ctrlKey || e.metaKey || !e.shiftKey && Math.abs(e.deltaY) >= 50 && !e.deltaX) {
    const r = canvas.getBoundingClientRect(), x = e.clientX - r.x, y = e.clientY - r.y;
    const k = Math.max(0.2, Math.min(2, view.k * Math.exp(-e.deltaY * (Math.abs(e.deltaY) < 50 ? 0.01 : 0.0015))));
    view.x = x - (x - view.x) * k / view.k; view.y = y - (y - view.y) * k / view.k; view.k = k;
  } else { view.x -= e.deltaX; view.y -= e.deltaY; }
  applyView();
}, { passive: false });
addEventListener("keydown", e => {
  if (e.target.closest("input, select, dialog")) return;
  if ((e.key === "Delete" || e.key === "Backspace") && selected) { e.preventDefault(); remove(selected); }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? travel(future, past) : travel(past, future); }
});

// --- graphiques ------------------------------------------------------------
function barWidth(xs, scale) {
  let gap = Infinity;
  for (let i = 1; i < xs.length; i++) gap = Math.min(gap, xs[i] - xs[i - 1]);
  const step = gap === Infinity ? 24 : gap * scale;
  return Math.max(1, Math.min(24, step > 5 ? step - 2 : step));
}
function range(p) {
  const pad = p.kind === "bars" ? 0 : p.width / 2;
  let a = p.x[0] - pad, b = p.x.at(-1) + pad;
  for (const [x] of p.atoms ?? []) { a = Math.min(a, x); b = Math.max(b, x); }
  if (a === b) { a -= 1; b += 1; }
  return [a, b];
}
// Nuage de points du plan complexe, à la même échelle sur les deux axes.
function plane(p, W, H, m) {
  const cut = v => { const s = [...v].sort((a, b) => a - b); return [s[0], s.at(-1)]; };
  const [a, b] = cut(p.x), [c, d] = cut(p.y), k = Math.min((W - m.l - m.r) / (b - a || 1), (H - m.t - m.b) / (d - c || 1));
  return { k, X: x => (W + m.l - m.r) / 2 + (x - (a + b) / 2) * k, Y: y => (H + m.t - m.b) / 2 - (y - (c + d) / 2) * k };
}
function cloud(p) {
  const W = 348, H = 300, m = { l: 46, r: 10, t: 10, b: 26 }, { k, X, Y } = plane(p, W, H, m);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart tall", role: "img", "aria-label": "Points tirés dans le plan complexe ; valeurs dans la table plus bas." });
  const inv = (v, o) => (v - o) / k;
  for (const t of ticks(inv(m.l, X(0)), inv(W - m.r, X(0)), 5)) s.append(svg("line", { x1: X(t), x2: X(t), y1: m.t, y2: H - m.b, class: t ? "gridline" : "axis" }),
    svg("text", { x: X(t), y: H - 9, "text-anchor": "middle" }, fmt(t)));
  for (const t of ticks(-inv(H - m.b, Y(0)), -inv(m.t, Y(0)), 5)) s.append(svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: t ? "gridline" : "axis" }),
    svg("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, fmt(t) + (t ? " i" : "")));
  const dots = p.x.map((x, i) => svg("circle", { cx: X(x), cy: Y(p.y[i]), r: 2.5, class: "dot" }));
  s.append(...dots);
  const tip = $("#tip"); let at = -1;
  s.addEventListener("pointermove", e => {
    const r = s.getBoundingClientRect(), x = (e.clientX - r.x) * W / r.width, y = (e.clientY - r.y) * H / r.height;
    const dist = i => Math.hypot(X(p.x[i]) - x, Y(p.y[i]) - y);
    dots[at]?.classList.remove("hot"); at = 0;
    p.x.forEach((_, i) => { if (dist(i) < dist(at)) at = i; });
    dots[at].classList.add("hot");
    tip.replaceChildren(el("b", {}, mean({ complex: true, mean: [p.x[at], p.y[at]] })), "module " + fmt(Math.hypot(p.x[at], p.y[at])));
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = e.clientY - 20 + "px";
  });
  s.addEventListener("pointerleave", () => { tip.hidden = true; dots[at]?.classList.remove("hot"); at = -1; });
  return s;
}
function sampling(n) {
  const count = el("input", { type: "number", min: 1, step: 1, value: draws.n }), seed = el("input", { type: "number", step: 1, min: 0, value: draws.seed, placeholder: "hasard" });
  count.oninput = () => draws.n = count.value; seed.oninput = () => draws.seed = seed.value;
  const get = (label, ids) => {
    const b = el("button", {}, label);
    b.onclick = async () => {
      b.disabled = true;
      try {
        const r = await fetch("/api/sample", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ graph, nodes: ids(), n: +draws.n, seed: draws.seed === "" ? null : +draws.seed }) });
        if (!r.ok) throw new Error((await r.json()).error);
        const url = URL.createObjectURL(await r.blob());
        el("a", { href: url, download: (ids().length > 1 ? "tirages" : n.name) + ".csv" }).click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      } catch (e) { status(e instanceof TypeError ? "Serveur arrêté : relance distgraph" : e.message, true); }
      b.disabled = false;
    };
    return b;
  };
  return [el("h2", {}, "Tirer des points (CSV)"),
    el("div", { className: "ask" }, el("label", {}, "Points ", count), el("label", {}, "Graine ", seed)),
    el("div", { className: "ask" }, get("Ce bloc", () => [n.id]),
      get("Tous les blocs, mêmes tirages", () => graph.nodes.filter(m => results[m.id] && !results[m.id].error).map(m => m.id)))];
}
const path = pts => "M" + pts.map(p => p.map(v => v.toFixed(2)).join(",")).join("L");
function sparkline(p) {
  const W = 194, H = 52, s = svg("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
  if (p.kind === "points") {
    const { X, Y } = plane(p, W, H, { l: 2, r: 2, t: 2, b: 2 });
    s.append(...p.x.slice(0, 250).map((x, i) => svg("circle", { cx: X(x), cy: Y(p.y[i]), r: 1, class: "dot" })));
    return s;
  }
  const [a, b] = range(p), X = x => 13 + (x - a) / (b - a) * (W - 26);
  const top = Math.max(...p.y) || 1, Y = y => H - 1 - y / top * (H - 4);
  marks(s, p, p.y, X, Y, H - 1, barWidth(p.x, (W - 26) / (b - a)));
  s.append(svg("line", { x1: 0, x2: W, y1: H - .5, y2: H - .5, class: "axis" }));
  return s;
}
function marks(s, p, ys, X, Y, base, bw) {
  if (p.kind === "bars" && ys === p.y)
    return p.x.map((x, i) => {
      const y = Math.min(Y(ys[i]), base - .5), l = X(x) - bw / 2, r = Math.min(4, bw / 2, base - y);
      const m = svg("path", { class: "bar", d: `M${l},${base}V${y + r}q0,${-r} ${r},${-r}h${bw - 2 * r}q${r},0 ${r},${r}V${base}Z` });
      s.append(m); return m;
    });
  let pts = p.x.map((x, i) => [X(x), Y(ys[i])]);
  if (p.kind === "bars") pts = pts.flatMap((q, i) => i ? [[q[0], pts[i - 1][1]], q] : [[q[0], base], q]);   // escalier
  else if (ys === p.y) pts = [[X(p.x[0] - p.width / 2), pts[0][1]], ...pts, [X(p.x.at(-1) + p.width / 2), pts.at(-1)[1]]];
  s.append(svg("path", { class: "area", d: path([[pts[0][0], base], ...pts, [pts.at(-1)[0], base]]) + "Z" }), svg("path", { class: "line", d: path(pts) }));
}
function ticks(a, b, n) {
  const raw = (b - a) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].find(m => m * mag >= raw) * mag, out = [];
  for (let i = Math.ceil(a / step - 1e-9); i * step <= b + step * 1e-9; i++) out.push(+(i * step).toPrecision(12));
  return out;
}
function chart(p) {
  const W = 348, H = 220, L = 46, R = 10, T = 10, B = 24, ys = mode === "cdf" ? p.cdf : p.y;
  const isP = mode === "cdf" || p.kind === "bars";
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", tabindex: 0,
    "aria-label": "Graphique de la distribution ; valeurs dans la table plus bas. Flèches pour parcourir." });
  const [a, b] = range(p), scale = (W - L - R - 24) / (b - a), X = x => L + 12 + (x - a) * scale;
  const top = mode === "cdf" ? 1 : Math.max(...ys) * 1.05 || 1, Y = y => H - B - y / top * (H - B - T);
  for (const t of ticks(0, top, 4)) s.append(svg("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), class: "gridline" }),
    svg("text", { x: L - 6, y: Y(t) + 4, "text-anchor": "end" }, isP ? pct(t) : fmt(t, 3)));
  const few = p.kind === "bars" && p.x.length <= 8 && p.x.every((x, i) => !i || (x - p.x[i - 1]) * scale > 32);
  for (const t of few ? p.x : ticks(a, b, 5)) s.append(svg("text", { x: X(t), y: H - 7, "text-anchor": "middle" }, fmt(t)));
  const bars = marks(s, p, ys, X, Y, H - B, barWidth(p.x, scale));
  const cross = svg("line", { y1: T, y2: H - B, class: "cross", visibility: "hidden" });
  s.append(svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" }), cross);
  const tip = $("#tip"); let at = -1;
  const show = i => {
    bars?.[at]?.classList.remove("hot"); at = i; bars?.[i].classList.add("hot");
    if (!bars) { cross.setAttribute("x1", X(p.x[i])); cross.setAttribute("x2", X(p.x[i])); cross.setAttribute("visibility", "visible"); }
    tip.replaceChildren(el("b", {}, isP ? pct(ys[i]) : fmt(ys[i], 3)), (mode === "cdf" ? "P(X ≤ " + fmt(p.x[i]) + ")" : isP ? "P(X = " + fmt(p.x[i]) + ")" : "densité en " + fmt(p.x[i])));
    tip.hidden = false;
    const r = s.getBoundingClientRect(), x = r.x + X(p.x[i]) * r.width / W;
    tip.style.left = Math.min(x + 12, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = r.y + Y(ys[i]) * r.height / H - 20 + "px";
  };
  const hide = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); bars?.[at]?.classList.remove("hot"); at = -1; };
  s.addEventListener("pointermove", e => {
    const r = s.getBoundingClientRect(), x = (e.clientX - r.x) * W / r.width;
    let best = 0; p.x.forEach((v, i) => { if (Math.abs(X(v) - x) < Math.abs(X(p.x[best]) - x)) best = i; });
    show(best);
  });
  s.addEventListener("pointerleave", hide); s.addEventListener("blur", hide);
  s.addEventListener("keydown", e => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (d) { e.preventDefault(); show(Math.max(0, Math.min(p.x.length - 1, at < 0 ? 0 : at + d))); }
  });
  return s;
}

// --- panneau de détail -------------------------------------------------------
function table(head, rows) {
  return el("table", {}, el("thead", {}, el("tr", {}, ...head.map(h => el("th", {}, h)))),
    el("tbody", {}, ...rows.map(r => el("tr", {}, ...r.map(c => el("td", {}, c))))));
}
function inspect() {
  const box = $("#inspector"), n = node(selected), r = results[selected];
  const focused = document.activeElement?.id === "ask", open = box.querySelector("details")?.open;
  $("#tip").hidden = true;
  box.classList.remove("stale");
  if (!n) return box.replaceChildren(el("p", {}, "Sélectionne un bloc pour voir sa distribution en détail."));
  const b = blocks[n.type];
  const parts = [el("h1", {}, n.name), el("p", {}, b.label + (b.help ? ". " + b.help : ""))];
  if (r?.error) parts.push(el("div", { className: "error" }, r.error));
  else if (r?.complex) {
    const stat = (l, v) => el("div", {}, el("span", {}, l), el("b", {}, v));
    parts.push(el("div", { className: "stats two" }, stat("Moyenne", mean(r)), stat("Écart-type √E|z − μ|²", fmt(r.std))), cloud(r.plot),
      el("p", {}, `${r.plot.x.length} points tirés. ` + (r.exact ? "Moyenne et écart-type exacts." : `Moyenne et écart-type simulés sur ${r.n.toLocaleString("fr-FR")} tirages.`)),
      el("p", {}, "Pour une courbe, un maximum ou un k-ième élément, ajoute un bloc « Fonction » : module, module carré, partie réelle…"),
      ...sampling(n),
      el("details", { open: !!open }, el("summary", {}, "Table des points"),
        el("div", { className: "scroll" }, table(["Re", "Im", "Module"], r.plot.x.map((x, i) => [fmt(x), fmt(r.plot.y[i]), fmt(Math.hypot(x, r.plot.y[i]))])))));
  } else if (r) {
    const stat = (l, v) => el("div", {}, el("span", {}, l), el("b", {}, fmt(v)));
    parts.push(el("div", { className: "stats" }, stat("Moyenne", r.mean), stat("Écart-type", r.std), stat("Médiane", r.quantiles[2][1])));
    const btn = (m, l) => { const x = el("button", { "aria-pressed": mode === m }, l); x.onclick = () => { mode = m; inspect(); }; return x; };
    parts.push(el("div", { className: "modes" }, btn("y", r.plot.kind === "bars" ? "Probabilités" : "Densité"), btn("cdf", "Cumul")), chart(r.plot));
    if (r.plot.atoms?.length) parts.push(el("h2", {}, "Masses ponctuelles, hors courbe"),
      el("div", { className: "scroll" }, table(["x", "P(X = x)"], r.plot.atoms.map(([x, p]) => [fmt(x), pct(p)]))));
    parts.push(el("p", {}, r.exact ? "Calcul exact." : `Simulé sur ${r.n.toLocaleString("fr-FR")} tirages ; erreur type sur la moyenne : ${fmt(r.stderr, 2)}.`));
    const ask = el("input", { id: "ask", type: "number", step: "any", value: asked[n.id] ?? "" });
    ask.oninput = () => { asked[n.id] = ask.value; clearTimeout(evalTimer); evalTimer = setTimeout(compute, 200); };
    parts.push(el("h2", {}, "Probabilité d'un seuil"), el("label", { className: "ask" }, "Seuil", ask));
    if (r.query && asked[n.id] !== "") parts.push(table(["", "Probabilité"], [["X ≥ " + fmt(r.query.x), pct(r.query.ge)], ["X ≤ " + fmt(r.query.x), pct(r.query.le)]]));
    parts.push(el("h2", {}, "Quantiles"), table(r.quantiles.map(([p]) => Math.round(p * 100) + " %"), [r.quantiles.map(([, v]) => fmt(v))]));
    parts.push(...sampling(n), el("details", { open: !!open }, el("summary", {}, "Table des valeurs"),
      el("div", { className: "scroll" }, table(["x", r.plot.kind === "bars" ? "P(X = x)" : "Densité", "P(X ≤ x)"],
        r.plot.x.map((x, i) => [fmt(x), r.plot.kind === "bars" ? pct(r.plot.y[i]) : fmt(r.plot.y[i], 3), pct(r.plot.cdf[i])])))));
  }
  box.replaceChildren(...parts);
  if (focused) $("#ask")?.focus();
}

// --- démarrage ---------------------------------------------------------------
$("#undo").onclick = () => travel(past, future);
$("#redo").onclick = () => travel(future, past);
$("#fit").onclick = fit;
$("#python").onclick = async () => {
  clearTimeout(evalTimer); await compute();
  $("#code pre").textContent = python; $("#copy").textContent = "Copier"; $("#code").showModal();
};
$("#copy").onclick = async () => { await navigator.clipboard.writeText(python); $("#copy").textContent = "Copié"; };
addEventListener("resize", drawWires);

const project = await (await fetch("/api/project")).json();
graph = { ...project.graph, nodes: project.graph.nodes ?? [], edges: project.graph.edges ?? [] };
graph.nodes.forEach((n, i) => { n.params ??= {}; n.x ??= 40 + 260 * (i % 4); n.y ??= 40 + 240 * Math.floor(i / 4); });
graph.edges.forEach(e => e.port ??= 0);
blocks = Object.fromEntries(project.blocks.map(b => [b.type, b]));
snapshot = JSON.stringify(graph);
$("#file").textContent = project.file; document.title = project.file + " · distgraph";
for (const g of new Set(project.blocks.map(b => b.group))) {
  $("#palette").append(el("h2", {}, g));
  for (const b of project.blocks.filter(b => b.group === g)) {
    const x = el("button", { title: b.help }, b.label); x.onclick = () => add(b.type); $("#palette").append(x);
  }
}
$("#undo").disabled = $("#redo").disabled = true;
$("#empty").hidden = graph.nodes.length > 0;
selected = graph.nodes.at(-1)?.id ?? null;
render(); await compute(); fit();
