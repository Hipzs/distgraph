// Affiche le rapport d'un bloc (voir metrics.py) : phrases, chiffres, tableaux et courbes, sans rien savoir du bloc.
// `ui` : les petits outils d'app.js. Les couleurs suivent l'ordre des courbes.

const color = i => `var(--c${i % 8 + 1})`;

export default function reports(ui) {
  const { el, svg, fmt, pct, prob, table, ticks, path, tipAt, swatch } = ui;
  const say = v => v === null || v === undefined ? "—" : typeof v === "number" ? fmt(v) : typeof v === "object" ? (v.p === null ? "—" : v.p > 0 && v.p < .001 ? prob(v.p) : pct(v.p)) : v;

  /** Plusieurs courbes ou nuages de points sur les mêmes axes. */
  function lines(c, small) {
    const [W, H, L, R, T, B] = small ? [194, 52, 3, 3, 4, 2] : [348, c.square ? 330 : 240, 50, 12, 14, 38];
    const lx = c.logx ? v => v > 0 ? Math.log10(v) : NaN : v => v, ly = c.logy ? v => v > 0 ? Math.log10(v) : NaN : v => v;
    const ok = v => Number.isFinite(v), list = c.lines.map((l, i) => ({ ...l, color: color(i), pts: l.x.map((x, k) => [x, l.y[k]]).filter(([x, y]) => x !== null && y !== null && ok(lx(x)) && ok(ly(y))) })).filter(l => l.pts.length);
    if (!list.length) return null;
    const zones = c.bands ?? [], xs = [...list.flatMap(l => l.pts.map(p => lx(p[0]))), ...(c.marks ?? []).map(m => lx(m[0]))].filter(ok), ys = [...list.flatMap(l => l.pts.map(p => ly(p[1]))), ...zones.flatMap(z => [...z.lo, ...z.hi].filter(v => v !== null).map(ly)), ...(c.levels ?? []).map(m => ly(m[0]))].filter(ok);
    let a = Math.min(...xs), b = Math.max(...xs), lo = Math.min(...ys), hi = Math.max(...ys);
    if (a === b) { a -= 1; b += 1; }
    if (c.unit === "%" && !c.logy) { lo = 0; hi = Math.min(1, hi > .5 ? 1 : hi * 1.08 || 1); } else if (!c.logy && lo >= 0 && lo < .5 * hi) lo = 0;
    if (lo === hi) { lo -= 1; hi += 1; }
    if (!c.square && !(c.unit === "%" && hi === 1)) hi += .04 * (hi - lo);
    let X = v => L + (lx(v) - a) / (b - a) * (W - L - R), Y = v => H - B - (ly(v) - lo) / (hi - lo) * (H - T - B);
    if (c.square) {           // une même échelle sur les deux axes
      const k = Math.min((W - L - R) / (b - a), (H - T - B) / (hi - lo)), mx = (a + b) / 2, my = (lo + hi) / 2;
      X = v => (L + W - R) / 2 + (v - mx) * k; Y = v => (T + H - B) / 2 - (v - my) * k;
      [a, b] = [mx - (W - L - R) / 2 / k, mx + (W - L - R) / 2 / k]; [lo, hi] = [my - (H - T - B) / 2 / k, my + (H - T - B) / 2 / k];
    }
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, ...(small ? { "aria-hidden": "true" } : { class: "chart scope", role: "img", "aria-label": `${c.title || c.ylab || "Courbes"} selon ${c.xlab} : ${list.map(l => l.name).join(", ")}` }) });
    // Graduations : rondes, ou des puissances de dix.
    const steps = (from, to, n, log) => !log ? ticks(from, to, n) : to - from > 1.5 ? ticks(Math.ceil(from - 1e-9), Math.floor(to + 1e-9), n).filter(Number.isInteger).map(k => 10 ** k) : [-1, 0, 1, 2].flatMap(k => [1, 2, 5].map(m => m * 10 ** (Math.floor(from) + k))).filter(v => Math.log10(v) >= from && Math.log10(v) <= to);
    const height = v => c.unit === "%" ? (v > 0 && v < 1e-3 ? prob(v) : pct(v)) : fmt(v, 3);
    if (!small) {
      for (const t of steps(lo, hi, 4, c.logy)) if (ly(t) <= hi + 1e-9 && ly(t) >= lo - 1e-9) s.append(svg("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), class: "gridline" }), svg("text", { x: L - 6, y: Y(t) + 4, "text-anchor": "end" }, height(t)));
      for (const t of steps(a, b, 5, c.logx)) if (lx(t) <= b + 1e-9 && lx(t) >= a - 1e-9) s.append(svg("text", { x: X(t), y: H - 22, "text-anchor": "middle" }, fmt(t, 3)));
      s.append(svg("text", { x: (L + W - R) / 2, y: H - 5, "text-anchor": "middle" }, c.xlab + (c.ylab ? ` · en hauteur : ${c.ylab}` : "")));
    }
    if (!c.square) s.append(svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" }));
    zones.forEach(z => { const k = z.x.map((x, i) => [x, z.lo[i], z.hi[i]]).filter(p => p.every(v => v !== null)); if (k.length) s.append(svg("path", { class: "area", style: `--series: ${color(z.of ?? 0)}; opacity: .2`, d: path([...k.map(p => [X(p[0]), Y(p[2])]), ...k.map(p => [X(p[0]), Y(p[1])]).reverse()]) + "Z" })); });
    for (const l of list) {
      const g = svg("g", { style: `--series: ${l.color}` });
      if (l.points) g.append(...(small ? l.pts.filter((_, i) => i % Math.ceil(l.pts.length / 150) === 0) : l.pts).map(p => svg("circle", { cx: X(p[0]), cy: Y(p[1]), r: small ? 1.1 : l.pts.length > 60 ? 1.8 : 3.2, class: l.pts.length > 60 ? "dot" : "bead" })));
      else g.append(svg("path", { class: "line", d: path(l.pts.map(p => [X(p[0]), Y(p[1])])), ...(l.dash ? { "stroke-dasharray": "6 4" } : {}), ...(l.bold && !small ? { style: "stroke-width: 3" } : l.thin ? { style: "stroke-width: 1.2" } : {}) }));
      s.append(g);
    }
    for (const [i, [x, text]] of (c.marks ?? []).entries()) if (ok(lx(x)) && lx(x) >= a && lx(x) <= b) {
      const left = X(x) > W - 80;
      s.append(svg("line", { x1: X(x), x2: X(x), y1: T, y2: H - B, class: "guide" }));
      if (!small) s.append(svg("text", { x: X(x) + (left ? -4 : 4), y: T + 8 + 13 * (i % 3), class: "cut-value", "text-anchor": left ? "end" : "start" }, text));
    }
    for (const [y, text] of c.levels ?? []) {
      s.append(svg("line", { x1: L, x2: W - R, y1: Y(y), y2: Y(y), class: "guide" }));
      if (!small) s.append(svg("text", { x: W - R - 2, y: Y(y) - 4, class: "cut-value", "text-anchor": "end" }, text));
    }
    if (small) return s;
    const bead = svg("circle", { r: 4, class: "bead", visibility: "hidden" }); s.append(bead);
    s.addEventListener("pointermove", e => {
      if (e.buttons) return;
      const box = s.getBoundingClientRect(), px = (e.clientX - box.x) * W / box.width, py = (e.clientY - box.y) * H / box.height;
      let best = Infinity, hit;
      for (const l of list) for (const p of l.pts) { const far = Math.hypot(X(p[0]) - px, (l.points ? 1 : .4) * (Y(p[1]) - py)); if (far < best) { best = far; hit = [l, p]; } }
      const [l, p] = hit;
      bead.setAttribute("cx", X(p[0])); bead.setAttribute("cy", Y(p[1])); bead.setAttribute("style", `--series: ${l.color}`); bead.setAttribute("visibility", "visible");
      tipAt(e, height(p[1]), l.name, el("br"), `${c.xlab || "x"} = ${fmt(p[0])}`);
    });
    s.addEventListener("pointerleave", () => { ui.hideTip(); bead.setAttribute("visibility", "hidden"); });
    const keys = list.length > 1 ? el("div", { className: "keys" }, ...list.map(l => el("div", { className: "key" }, swatch(l), el("span", {}, l.name)))) : "";
    return [c.title ? el("h3", { className: "chart-title" }, c.title) : "", s, keys];
  }

  const stats = list => el("div", { className: "stats" + (list.length % 3 && list.length % 2 === 0 ? " two" : "") }, ...list.map(([name, v]) => el("div", {}, el("span", {}, name), el("b", {}, say(v)))));
  /** [nom, part totale, part seule] : une barre claire, et dedans une barre pleine. */
  const bars = rows => el("div", { className: "ranges" }, ...rows.flatMap(([name, all, alone]) => { const rail = el("i"), wide = el("s"), bar = el("u"); wide.style.width = 100 * all + "%"; bar.style.width = 100 * alone + "%"; rail.append(wide, bar); return [el("span", {}, name), rail, el("span", {}, pct(alone))]; }));
  /** Le rapport entier, pour le panneau de droite. */
  function full(parts) {
    return (parts ?? []).flatMap(p => p.title ? [el("h2", {}, p.title)] : p.text ? [el("p", {}, p.text)] : p.stats ? [stats(p.stats)]
      : p.table ? [el("div", { className: "scroll words" }, table(p.table.head, p.table.rows.map(r => r.map(say))))] : p.chart ? lines(p.chart) ?? [] : p.bars ? [bars(p.bars)] : []);
  }
  const mini = parts => { const c = parts?.find(p => p.chart); return c ? lines(c.chart, true) : null; };
  const headline = parts => { const s = parts?.find(p => p.stats)?.stats[0]; return s ? [s[0], say(s[1])] : null; };
  return { full, mini, headline, lines, say, stats };
}

/** « 0:0 ; 1:2 » -> [[0, 0], [1, 2]] ; ce qui n'est pas un point est ignoré. */
export const pointsOf = text => String(text).split(/[;\n]/).map(t => t.split(":").map(v => parseFloat(v.replace(",", ".")))).filter(p => p.length === 2 && p.every(Number.isFinite)).sort((a, b) => a[0] - b[0]);
const STEPS = 24;
const heightAt = (pts, x) => {
  const i = pts.findIndex(p => p[0] >= x);
  if (i < 0) return pts.at(-1)?.[1] ?? 0;
  if (!i) return pts[0][1];
  const [u, v] = [pts[i - 1], pts[i]];
  return u[1] + (v[1] - u[1]) * (x - u[0]) / (v[0] - u[0] || 1);
};
/** Une courbe qu'on trace au doigt. `get` et `set` lisent et écrivent le texte des points ; `done` à la fin du geste. */
export function pad({ el, svg, path, fmt }, get, set, done, numeric) {
  const W = 224, H = 120, B = 6, T = 8;
  let pts = pointsOf(get());
  if (pts.length < 2) pts = [[0, 0], [1, 1], [2, 0]];
  let [a, b] = [pts[0][0], pts.at(-1)[0]];
  const top = Math.max(...pts.map(p => p[1])) || 1;
  let h = Array.from({ length: STEPS + 1 }, (_, i) => heightAt(pts, a + (b - a) * i / STEPS) / top);
  const X = i => 4 + i / STEPS * (W - 8), Y = v => H - B - v * (H - B - T);
  const area = svg("path", { class: "area", style: "opacity: .25" }), line = svg("path", { class: "line" });
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "pad", role: "img", "aria-label": "Courbe à tracer au doigt ou à la souris" }, svg("line", { x1: 4, x2: W - 4, y1: H - B, y2: H - B, class: "axis" }), area, line);
  const draw = () => { const p = h.map((v, i) => [X(i), Y(v)]); line.setAttribute("d", path(p)); area.setAttribute("d", path([[X(0), Y(0)], ...p, [X(STEPS), Y(0)]]) + "Z"); };
  const write = () => set(h.map((v, i) => `${+(a + (b - a) * i / STEPS).toPrecision(6)}:${+(10 * v).toFixed(2)}`).join(" ; "));
  let last = null;
  const at = e => { const r = s.getBoundingClientRect(); return [Math.max(0, Math.min(STEPS, ((e.clientX - r.x) * W / r.width - 4) / (W - 8) * STEPS)), Math.max(0, Math.min(1, (H - B - (e.clientY - r.y) * H / r.height) / (H - B - T)))]; };
  const move = e => {
    const [x, v] = at(e), [x0, v0] = last ?? [x, v], from = Math.round(Math.min(x, x0)), to = Math.round(Math.max(x, x0));
    for (let i = from; i <= to; i++) h[i] = x === x0 ? v : v0 + (v - v0) * Math.max(0, Math.min(1, (i - x0) / (x - x0)));
    last = [x, v]; draw();
  };
  s.addEventListener("pointerdown", e => { if (e.button) return; e.stopPropagation(); e.preventDefault(); document.activeElement?.blur(); s.setPointerCapture(e.pointerId); last = null; move(e); });
  s.addEventListener("pointermove", e => { if (last) move(e); });
  for (const t of ["pointerup", "pointercancel"]) s.addEventListener(t, () => { if (!last) return; last = null; if (!h.some(v => v > 0)) h[Math.round(STEPS / 2)] = .5; draw(); write(); done(); });
  const end = (label, value, put) => { const i = el("input", { value: fmt(value).replace(/\s/g, ""), inputMode: "decimal", "aria-label": label }); i.onchange = () => { const v = numeric(i.value), good = typeof v === "number" && put(v); i.setAttribute("aria-invalid", !good); if (good) { write(); done(); } }; return i; };
  draw();
  return el("div", { className: "param wide" }, el("span", {}, "Trace la courbe : haut, c'est fréquent"), s, el("div", { className: "param span" },
    el("label", {}, "de ", end("Valeur la plus basse", a, v => v < b && (a = v, true))), el("label", {}, "à ", end("Valeur la plus haute", b, v => v > a && (b = v, true)))));
}
