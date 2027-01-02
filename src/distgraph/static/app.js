import { math } from "./math.js";
import { apply, projectText } from "./assistant.js";
import * as C from "./composite.js";
import * as llm from "./llm.js";
import * as voice from "./voice.js";
import * as photo from "./photo.js";
import * as L from "./learn.js";
import reports, { pad } from "./report.js";
import studies from "./study.js";
import * as units from "./units.js";
import ribbon from "./ribbon.js";
import { phrase } from "./phrase.js";
import picker from "./picker.js";
import columnFields, { columnsOf } from "./table.js";
import { icon } from "./icons.js";
import exercises from "./exercises.js";

const $ = s => document.querySelector(s);
const canvas = $("#canvas"), layer = $("#nodes"), wires = $("#wire-layer");
const SVG = "http://www.w3.org/2000/svg";

// `root` est le projet ; `graph` est ce qui est affiché : le projet, ou l'intérieur d'un bloc composé (le dernier de `inside`).
let root, inside = [], shown = {};
let graph, blocks, matrices = {}, results = {}, python = "", selected = null, mode = "y";
let view = { x: 0, y: 0, k: 1 }, asked = {}, draws = { n: 1000, seed: "" };
let past = [], future = [], snapshot = "";
let evalTimer, saveTimer, evalRun = 0;
let computing = true, learning = false, tried = new Set(), steps = {}, added = 0;       // calcul en cours, règles déjà cherchées, développement affiché

// --- petits outils ---------------------------------------------------------
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props))
    k in e && k !== "list" ? e[k] = v : e.setAttribute(k, v);
  e.append(...kids);
  return e;
}
function svg(tag, attrs = {}, ...kids) {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids.filter(k => k !== undefined));
  return e;
}
const fmt = (x, d = 4) => x == null ? "—"
  : x !== 0 && (Math.abs(x) >= 1e7 || Math.abs(x) < 1e-4)
    ? x.toExponential(2).replace(".", ",")
    : x.toLocaleString("fr-FR", { maximumSignificantDigits: Math.max(d, String(Math.trunc(Math.abs(x))).length) });
const pct = p => p > 0 && p < 1e-4 ? "< 0,01 %" : p < 1 && p > 0.9999 ? "> 99,99 %"
  : (100 * p).toLocaleString("fr-FR", { maximumFractionDigits: 2 }) + " %";
/** Simulé et jamais vu (ou toujours vu) : une borne à 95 %, pas « 0 % ». */
const bound = r => !r.exact && r.n && (r.mean === 0 || r.mean === 1) ? 3 / r.n : 0;
const eventChance = r => r.exact && r.plot?.x?.length > 1 && (r.mean === 1 || r.mean <= 1e-299) ? r.mean === 1 ? "presque 100 %" : "< 10⁻²⁹⁹" : bound(r) ? r.mean ? `> ${(100 - 100 * bound(r)).toLocaleString("fr-FR", { maximumSignificantDigits: 6 })} %` : `< ${chance(bound(r))}` : chance(r.mean);
/** Ce qu'il faut savoir avant de croire une moyenne simulée. */
const warning = r => r.no_mean ? el("p", { className: "error" }, "Pas de moyenne : des valeurs immenses reviennent trop souvent (diviseur proche de 0, ou queue très lourde). Lis plutôt la médiane ou les quantiles.")
  : r.no_std ? el("p", { className: "error" }, "Écart-type infini : la moyenne existe, mais elle se stabilise très lentement. Lis plutôt la médiane.") : r.unstable ? el("p", { className: "error" }, "Moyenne peu sûre : quelques tirages énormes pèsent presque tout. Lis plutôt la médiane.") : "";
/** La probabilité d'un événement : 8,3 %, et 8,3 × 10⁻³ sous 1 %. */
const chance = p => {
  if (p == null) return "—";
  if (!(p > 0 && p < .01)) return p < 1 && p > .9999 ? "> 99,99 %" : (100 * p).toLocaleString("fr-FR", { maximumSignificantDigits: p > .99 ? 4 : 3 }) + " %";
  const [m, e] = p.toExponential(2).split("e");
  return `${(+m).toLocaleString("fr-FR")} × 10⁻${[...String(-e)].map(d => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]).join("")}`;
};
/** Ces blocs valent 1 si un événement arrive, 0 sinon : leur moyenne est une probabilité, et s'affiche ainsi. */
const isEvent = n => ["compare", "logic", "tolerance", "strength", "bernoulli", "logistic", "naive_bayes"].includes(n.type) || n.type === "conditional" && shown[n.id] === 1;
// Le graphe et les seules matrices importées qu'il utilise encore.
function payload(g = graph, defs = root.custom) {
  const custom = C.closure([...g.nodes, ...(g === graph ? [] : inside.map(type => ({ type })))], defs);
  const keys = [g, ...Object.values(custom)].flatMap(d => d.nodes.map(n => n.params.cov?.ref)).filter(k => k && matrices[k]), { custom: _, ...rest } = g;
  return { ...rest, ...(Object.keys(custom).length ? { custom } : {}), ...(keys.length ? { matrices: Object.fromEntries(keys.map(k => [k, matrices[k]])) } : {}) };
}
// Un bloc composé peut avoir plusieurs sorties : « n5 » est la première, « n5:1 » la suivante.
const outKey = (id, out) => out ? `${id}:${out}` : id;
const source = e => results[outKey(e.from, e.out)];
const keyOf = id => outKey(id, shown[id] < (blocks[node(id)?.type]?.outputs?.length ?? 0) ? shown[id] : 0);
function setGraph(g) {
  if (inside.length) root.custom[inside.at(-1)] = g; else root = g;
  graph = g;
}
// Les blocs composés du projet s'ajoutent au catalogue, avec leurs ports et leurs réglages du moment.
function register() {
  for (const k of Object.keys(blocks)) if (C.isCustom(k)) delete blocks[k];
  for (const [k, def] of Object.entries(root.custom)) blocks[k] = C.describe(k, def);
}
const typeOf = r => !r || r.error ? null : r.complex ? "complex" : "real";
const NATURES = { point: "fixe", discrete: "discret", continuous: "continu", mixed: "mixte" };
const typeName = r => ((r.complex ? "complexe " : "réel ") + (NATURES[r.nature] ?? "")).trim() + (r.vector ? " × " + r.dim : "");
/** Un chiffre simulé, sans les décimales que son erreur rend fausses. */
const sure = (x, e) => { if (x == null || !(e > 0) || !(e < Infinity)) return x; const p = 10 ** Math.floor(Math.log10(e)); return p < 1 ? +(Math.round(x / p) * p).toPrecision(12) + 0 : x; };
const mean = r => typeof r.mean === "number" || !r.complex ? withUnit(sure(r.mean, r.stderr), r.unit)
  : `${fmt(r.mean[0], 3)} ${r.mean[1] < 0 ? "−" : "+"} ${fmt(Math.abs(r.mean[1]), 3)} i${r.unit ? " " + r.unit : ""}`;
const node = id => graph.nodes.find(n => n.id === id);
// Deux moteurs possibles : le serveur local, ou Python dans le navigateur (site web).
const web = document.documentElement.dataset.mode === "web" ? await import("./web.js") : null;
const saved = web ? "Enregistré dans ce navigateur" : "Enregistré";
async function post(path, body, early) {
  if (web) return web.call(path, body, early);
  let r;
  try {
    r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch { throw new Error("Serveur arrêté : relance distgraph"); }
  if (r.ok && path === "/api/sample") return r.text();
  const data = await r.json();
  if (!r.ok) throw new Error(data.error);
  return data;
}
function download(text, name, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  el("a", { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function status(text, bad = false) { $("#status").textContent = text; $("#status").title = text; $("#status").className = bad ? "bad" : text === "Enregistré" ? "quiet" : ""; }

// --- petits écrans : la palette et le détail s'ouvrent par-dessus le graphe -------------
const small = matchMedia("(max-width: 760px), (max-height: 500px) and (pointer: coarse)");
function sheet(name) {
  document.body.dataset.sheet = name;
  if (name === "detail") $("#inspector").scrollTop = 0;
  $("#show-detail").setAttribute("aria-pressed", name === "detail"); around();
}
$("#show-detail").onclick = () => sheet(document.body.dataset.sheet === "detail" ? "" : "detail");
// Amène un bloc à une taille lisible.
function zoomTo(id) {
  const box = layer.querySelector(`[data-id="${id}"]`);
  if (!box) return;
  const w = canvas.clientWidth, bar = $("#over").offsetHeight, k = Math.min(1, (w - 48) / box.offsetWidth);
  view = { k, x: w / 2 - (box.offsetLeft + box.offsetWidth / 2) * k, y: bar + Math.max(12, (canvas.clientHeight - bar - 66 - box.offsetHeight * k) / 2) - box.offsetTop * k };
  applyView();
}

// --- onglets ------------------------------------------------------------------
// Un onglet est un cas à part : ses blocs, ses variables et son propre « Annuler ». Celui qu'on regarde vit dans
// `root`, `past`, `view`… ; park() le range dans son objet, load() en sort un autre.
let tabs = [], tab = null, closed = null;
const newTab = (name, g = { nodes: [], edges: [], variables: [] }) => { const root = normalize(g); return { name, root, past: [], future: [], snapshot: JSON.stringify(root), view: null, selected: root.nodes.at(-1)?.id ?? null, inside: [], results: {}, known: {} }; };
const park = () => tab && Object.assign(tab, { root, past, future, snapshot, view, selected, inside, results, known });
const blank = () => !root.nodes.length && !root.variables.length && !tab?.exercise;
function freeTab(name, except) {
  const base = name.replace(/ \d+$/, "");
  let i = base === name ? 2 : 1, free = name;
  while (tabs.some(t => t !== except && t.name === free)) free = `${base} ${i++}`;
  return free;
}
function load(t) {
  tab = t; evalRun++; clearTimeout(evalTimer);        // un calcul en route pour l'autre onglet est ignoré
  ({ root, past, future, snapshot, selected, inside, results, known } = t);
  graph = inside.length ? root.custom[inside.at(-1)] : root;
  asked = {}; shown = {}; openNode = null; S.forget(); arm(null); for (const k in sweeps) delete sweeps[k]; pick(null); register(); $("#look").hidden = true; $("#look").className = "";
  $("#undo").disabled = !past.length; $("#redo").disabled = !future.length; $("#empty").hidden = graph.nodes.length > 0;
  if (t.exercise) X.bar(t.exercise);
  render(); renderTabs();
  if (t.view) { view = t.view; applyView(); } else fit();
  schedule(0);
}
function switchTo(t) { if (t === tab) return; park(); if (small.matches) sheet(""); load(t); store(0); }
function openTab(t) { park(); tabs.splice(tabs.indexOf(tab) + 1, 0, t); switchTo(t); }
/** Ferme un onglet ; s'il n'était pas vide, un bandeau propose de le rouvrir. */
function closeTab(t, quiet = false) {
  park();
  const at = tabs.indexOf(t), empty = !t.root.nodes.length && !t.root.variables.length;
  tabs.splice(at, 1);
  if (t === tab) load(tabs[Math.min(at, tabs.length - 1)]); else renderTabs();
  store(0);
  if (quiet || empty) return;
  closed = { t, at };
  $("#look").replaceChildren(el("p", {}, `L'onglet « ${t.name} » est fermé.`), el("div", { className: "actions" }, button("Le rouvrir", () => { tabs.splice(closed.at, 0, closed.t); switchTo(closed.t); }, { className: "main" })),
    button("×", () => { $("#look").hidden = true; }, { "aria-label": "Fermer ce message", className: "remove" }));
  $("#look").hidden = false;
}
function renameTab(t, on) {
  const field = el("input", { value: t.name, maxLength: 40, "aria-label": "Nom de l'onglet", spellcheck: false });
  let done = false;
  const end = keep => { if (done) return; done = true; const name = field.value.trim(); if (keep && name && name !== t.name) { t.name = name; store(0); } on.textContent = on.title = t.name; field.replaceWith(on); };       // sans redessiner la barre : le clic qui quitte le champ peut viser un autre onglet
  field.onblur = () => end(true); field.onkeydown = e => { if (e.key === "Enter") end(true); if (e.key === "Escape") end(false); };
  on.replaceWith(field); field.select();
}
function renderTabs() {
  const bar = $("#tabs");
  bar.replaceChildren(...tabs.map(t => {
    const b = button(t.name, () => t === tab ? renameTab(t, b) : switchTo(t), { title: t === tab ? "Cliquer pour renommer" : t.name });
    if (t === tab) b.setAttribute("aria-current", "page");
    const box = el("div", { className: "tab" + (t === tab ? " on" : "") }, b, ...(tabs.length > 1 ? [button("×", () => closeTab(t), { className: "remove", title: "Fermer cet onglet", "aria-label": `Fermer l'onglet ${t.name}` })] : []));
    box.onmousedown = e => { if (e.button === 1) e.preventDefault(); };
    box.onauxclick = e => { if (e.button === 1 && tabs.length > 1) { e.preventDefault(); closeTab(t); } };       // clic molette, comme dans un navigateur
    return box;
  }), button("+ Onglet", () => openTab(newTab(freeTab("Cas 1"))), { title: "Un nouvel onglet, vide", className: "plus" }),
    button("Dupliquer l'onglet", () => openTab(Object.assign(newTab(freeTab(tab.name), structuredClone(root)), { view: { ...view } })), { title: "Une copie de cet onglet, pour essayer un autre cas" }),
    ...(copied ? [button(copied.nodes.length > 1 ? `Coller ${copied.nodes.length} blocs` : "Coller le bloc", paste, { title: "Ctrl+V", className: "main" })] : []));
  showTab();
}
/** L'onglet actif reste entier, à gauche de « + Onglet » qui flotte au bord. */
function showTab() {
  const bar = $("#tabs"), on = bar.querySelector(".on"), plus = bar.querySelector(".plus");
  if (!on) return;
  const b = bar.getBoundingClientRect(), t = on.getBoundingClientRect(), over = t.right - (b.right - plus.offsetWidth - 8);
  bar.scrollLeft += t.left < b.left ? t.left - b.left : over > 0 ? Math.min(over, t.left - b.left) : 0;
}
new ResizeObserver(showTab).observe($("#tabs"));
$("#tabs").addEventListener("wheel", e => { if (!e.deltaX) { $("#tabs").scrollLeft += e.deltaY; e.preventDefault(); } }, { passive: false });
/** Le fichier du projet : l'onglet affiché en premier plan (c'est lui que lit Python), les autres dans `tabs`. */
function everything() {
  const now = whole(JSON.parse(snapshot));
  // Un exemple resté intact est noté comme tel : après un rechargement, l'exemple suivant reprend encore son onglet.
  const label = t => ({ name: t.name, ...(t.exercise ? { exercise: t.exercise } : {}), ...(t.from !== undefined && !(t === tab ? past : t.past).length ? { example: true } : {}) });
  return tabs.length < 2 && tab.name === "Cas 1" && !tab.exercise ? now : { ...now, tabs: tabs.map(t => t === tab ? label(t) : { ...label(t), graph: whole(t.root) }) };
}
/** Les onglets d'un fichier ; `read` contrôle et complète chaque projet. */
function tabsOf(file, read, name = "Cas 1") {
  const { tabs: list, ...front } = file, all = Array.isArray(list) && list.length ? list.slice(0, 50) : [{ name }];
  let main = null;
  const made = all.map(t => { const own = !t?.graph && !main, g = own ? front : t?.graph; if (!g) return null; Object.assign(matrices, g.matrices); const n = newTab(String(t.name ?? name).slice(0, 40), read(g)); if (t.example) n.from = null; if (X.of(t.exercise)) n.exercise = t.exercise; if (own) main = n; return n; }).filter(Boolean);
  return { made, main: main ?? made[0] };
}

// --- modifications, historique, enregistrement -------------------------------
let typing = null;          // le champ en cours de frappe
addEventListener("focusin", () => typing = null);
function changed({ redraw = true, compute = true } = {}) {
  if (inside.length) C.refreshPorts(root, inside.at(-1));
  const now = JSON.stringify(root);
  if (now === snapshot) return;
  register();
  // Les frappes d'affilée dans un même champ font une seule modification : un seul « Annuler ».
  const f = document.activeElement, field = f?.matches("textarea, input:not([type=range], [type=checkbox])") ? f : null;
  if (!field || field !== typing) { past.push(snapshot); if (past.length > 200) past.shift(); }
  typing = field;
  future = []; snapshot = now;
  after(redraw, compute);
}
function after(redraw, compute) {
  if (redraw) render();
  if (compute) schedule();
  $("#undo").disabled = !past.length; $("#redo").disabled = !future.length;
  $("#empty").hidden = graph.nodes.length > 0;
  store();
}
function store(wait = 500) {
  clearTimeout(saveTimer);
  status("Modifications en cours…");
  saveTimer = setTimeout(save, wait);
}
const whole = g => payload(g, g.custom);
async function save() {
  const sent = snapshot;
  try {
    await post("/api/save", { graph: everything() });
    if (sent === snapshot) status(saved);
    if (small.matches) setTimeout(() => $("#status").textContent === saved && status(""), 1500);
    return true;
  } catch (e) { status("Non enregistré. " + e.message, true); }
}
function travel(from, to) {
  if (!from.length) return;
  typing = null; to.push(snapshot); snapshot = from.pop(); root = JSON.parse(snapshot);
  while (inside.length && !root.custom[inside.at(-1)]) inside.pop();
  graph = inside.length ? root.custom[inside.at(-1)] : root; register();
  if (!node(selected)) selected = null;
  after(true, true);
  const c = canvas.getBoundingClientRect();
  if (graph.nodes.length && ![...layer.children].some(e => { const r = e.getBoundingClientRect(); return r.right > c.left && r.left < c.right && r.bottom > c.top && r.top < c.bottom; })) fit();       // rien à l'écran : on y revient
}
// Un bloc est « en calcul » seulement si son propre résultat va changer : lui, ou un bloc branché avant lui, a été
// modifié depuis le dernier calcul ; ou SymPy cherche sa formule en ce moment.
let known = {}, sought = null;      // causes des résultats affichés, règle cherchée
const rules = n => { const r = results[n.id]; return !!r?.learn && ruleOf(r) === sought; };
const pending = (n, now) => !isPanel(n) && computing && (now[n.id] !== known[n.id] || !results[keyOf(n.id)]) || rules(n);
const ruleOf = r => r.learn.key + " " + r.learn.values.join(" ");
function showBusy() {
  const now = computing ? C.causes(graph, root.custom) : {};
  for (const n of graph.nodes) {
    const box = layer.querySelector(`[data-id="${n.id}"]`), busy = pending(n, now);
    if (computing) box?.querySelector(".result")?.classList.toggle("stale", busy);
    if (computing && n.id === selected) $("#inspector").classList.toggle("stale", busy);
    box?.classList.toggle("busy", busy); box?.setAttribute("aria-busy", busy);
  }
}
// SymPy cherche la formule des blocs que le moteur ne sait que simuler ; une fois trouvée, elle est gardée.
async function learn(id) {
  if (learning) return;
  const wanted = () => graph.nodes.map(n => results[n.id]).find((r, i) => r?.learn && !tried.has(ruleOf(r)) && (!id || graph.nodes[i].id === id));
  learning = true;
  try {
    for (let r; !computing && (r = wanted());) {
      sought = ruleOf(r); showBusy(); inspect();
      const { learned, push } = await post("/api/learn", r.learn);
      if (push) added++;
      tried.add(ruleOf(r));
      if (learned) { computing = true; await compute(); }
    }
  } catch (e) { graph.nodes.forEach(n => results[n.id]?.learn && tried.add(ruleOf(results[n.id]))); if (web) status(e.message, true); }
  learning = false; sought = null;
  showBusy(); inspect();
}
/** Attend la fin de la frappe ; à l'ouverture d'un onglet, rien à attendre. */
function schedule(wait = 150) {
  computing = true; showBusy(); X.progress();
  clearTimeout(evalTimer); evalTimer = setTimeout(compute, wait);
}
let retries = 0, waitingLetters = false;          // les nombres sont là, les formules avec les variables pas encore
async function compute() {
  const run = ++evalRun, x = asked[selected];
  const query = selected && x !== undefined && x !== "" ? { node: keyOf(selected), x: +x } : null;
  // Les vecteurs coûtent cher : un brouillon d'abord, le calcul complet ensuite.
  // Après un rechargement, le même projet retrouve tout de suite son dernier calcul, lettres comprises.
  const sent = payload(), old = web && !query && await web.recall(sent);
  if (run !== evalRun) return;
  if (old) {
    ({ results, python } = old); computing = false; known = C.causes(graph, root.custom); waitingLetters = false;
    graph.nodes.forEach(showResult); showBusy(); drawWires(); inspect(); sweepAll();
    if (graph.variables?.length) web.warm();
    return;
  }
  waitingLetters = !!web && !!graph.variables?.length;
  const passes = graph.nodes.some(n => n.type === "vector" || n.params.dim !== undefined && n.params.dim !== 1 && n.params.dim !== "1") ? [true, false] : [false];
  try {
    for (const draft of passes) {
      if (!draft && passes.length > 1) await new Promise(ok => setTimeout(ok, 400));
      if (run !== evalRun) return;
      const now = C.causes(graph, root.custom), r = await post("/api/evaluate", { graph: payload(), query, draft }, part => {
        // Chaque bloc s'affiche dès qu'il est prêt, sans attendre les autres.
        if (run !== evalRun || inside.length) return;
        for (const [id, one] of Object.entries(part)) if (node(id) && (pending(node(id), now) || results[id]?.early)) { results[id] = one; known = { ...known, [id]: now[id] }; showResult(node(id)); }
        showBusy();
      });
      if (run !== evalRun) return;
      ({ results, python } = r);
      if (!draft) { computing = false; known = now; }
      waitingLetters = false; retries = 0;
      graph.nodes.forEach(showResult); showBusy(); drawWires(); inspect();
      if (web && !draft && !query) web.remember(sent, r);
    }
    sweepAll();
    if (!web) learn();        // en ligne, SymPy est long à charger : un bouton le propose
  } catch (e) {
    if (run === evalRun) {
      computing = false; showBusy(); status(e.message, true);
      if (waitingLetters && retries++ < 5) setTimeout(() => { if (run === evalRun) { status(""); compute(); } }, 15000);
    }
  }
}
addEventListener("online", () => { if (waitingLetters && !computing) { retries = 0; compute(); } });

// Pendant qu'un curseur bouge : un brouillon à la fois, le suivant part dès que le précédent est rendu.
let flying = false, again = false;
async function live() {
  clearTimeout(evalTimer);
  if (flying) { again = true; return; }
  flying = true;
  do {
    again = false;
    const run = ++evalRun;
    try {
      const r = await post("/api/evaluate", { graph: payload(), draft: true });
      if (run === evalRun) { ({ results, python } = r); graph.nodes.forEach(showResult); drawWires(); inspect(); }
    } catch (e) { if (run === evalRun) status(e.message, true); }
  } while (again);
  flying = false;
  sweepAll();
}
// Un pas « rond » : 0,01, 0,02, 0,05, 0,1…
const nice = x => { const m = 10 ** Math.floor(Math.log10(x)); return [1, 2, 5, 10].find(k => k * m >= x * .999) * m; };
// Étendue du curseur : les limites du réglage quand elles sont proches, sinon jusqu'au double de la valeur.
function span(v, { min, max, int, log }) {
  // Logarithmique : chaque pas multiplie la valeur, sur quatre à cinq puissances de 10 autour d'elle.
  if (log && v > 0) { const d = Math.floor(Math.log10(v)); return { log: true, a: int ? Math.max(0, d - 2) : d - 2, b: d + 3, step: .01 }; }
  if (min > 0 && max <= 1) return { log: true, a: Math.log10(Math.min(1e-6, v)), b: Math.log10(v > .5 ? max : .5) };
  if (min != null && max != null && max - min <= 1) return { a: min, b: max, step: (max - min) / 100 };
  let b = v ? nice(2 * Math.abs(v)) : 5, a = min > 0 && !int ? b / 200 : min ?? -b;
  if (int) b = Math.max(10, b);
  if (max != null) b = Math.min(b, max);
  if (v < 0 && b < v) b = 0;
  return { a, b, step: int ? 1 : nice((b - a) / 200) };
}
// Le curseur d'un champ : `get` et `set` lisent et écrivent la valeur ; caché quand le champ contient une expression.
function slider(field, label, limits, get, set) {
  const bar = el("input", { type: "range", className: "slider", "aria-label": label + ", curseur" });
  let s;
  const place = () => {
    const v = get();
    bar.hidden = typeof v !== "number" || limits.min != null && v < limits.min || limits.max != null && v > limits.max;
    if (bar.hidden) return;
    s = span(v, limits);
    bar.min = s.a; bar.max = s.b; bar.step = s.log ? s.step ?? .02 : limits.int ? 1 : "any"; bar.value = s.log ? Math.log10(v) : v;
    bar.title = s.log ? s.step ? `De ${fmt(10 ** s.a)} à ${fmt(10 ** s.b)}, échelle logarithmique` : "" : `De ${fmt(s.a)} à ${fmt(s.b)}`;
    if (limits.ends) limits.ends.textContent = s.step && s.log ? `${fmt(10 ** s.a)} à ${fmt(10 ** s.b)}` : "";
  };
  bar.oninput = () => {
    const x = s.log ? limits.int ? Math.max(1, Math.round(10 ** bar.value)) : +(10 ** bar.value).toPrecision(s.step ? 3 : 2) : +Math.min(s.b, Math.max(s.a, Math.round(bar.value / s.step) * s.step)).toPrecision(10);
    if (x === get()) return;
    field.value = set(x) ?? x; field.removeAttribute("aria-invalid"); live();
  };
  bar.onchange = () => { place(); changed({ redraw: false }); renderVariables(); };
  field.addEventListener("input", place);
  place();
  return bar;
}

// --- blocs d'affichage : Curseurs et Scope --------------------------------------------
// Ils vivent dans le projet comme les autres blocs, mais le calcul les ignore (PANELS dans composite.py).
const PANELS = {
  sliders: { label: "Curseurs", inputs: [], help: "Un curseur pour chaque variable choisie : tout suit pendant que tu le bouges." },
  scope: { label: "Scope", inputs: [{ name: "distributions, seuils", accepts: "réel ou complexe" }], variadic: true, help: "Superpose jusqu'à 8 distributions : réelles, complexes ou vecteurs. Un seuil, un test ou une comparaison devient une barre verticale ; avec des valeurs complexes, un cercle de ce module. Coche ce que tu veux voir.",
    params: [{ name: "view", label: "Affichage", default: "y", kind: "choice", min: null, max: null, choices: [["y", "distributions"], ["cdf", "cumuls"]] }] },
  profile: { label: "Scope d'une loi", inputs: [{ name: "distribution", accepts: "réel ou complexe" }], help: "Tout sur une seule distribution : densité (PDF), répartition (CDF), queue, quantiles, taux de risque et nombres clés.",
    params: [{ name: "view", label: "Affichage", default: "pdf", kind: "choice", min: null, max: null, choices: [["pdf", "densité (PDF)"], ["cdf", "répartition (CDF)"], ["tail", "queue 1 − F, échelle log"], ["quantiles", "quantiles"], ["hazard", "taux de risque"]] },
      { name: "part", label: "Regarder", default: "abs", kind: "choice", min: null, max: null, choices: [["abs", "module"], ["real", "partie réelle"], ["imag", "partie imaginaire"], ["phase", "phase"]] },
      { name: "element", label: "Élément", default: 1, kind: "int", min: 1, max: 256, choices: [] }] },
  curve: { label: "Courbe de réponse", inputs: [{ name: "résultats", accepts: "réel" }], variadic: true, help: "Trace un résultat selon une variable : les blocs branchés sont recalculés pour chacune de ses valeurs." },
  map: { label: "Surface de réponse", inputs: [{ name: "résultat", accepts: "réel" }], help: "Trace un résultat selon deux variables, en couleurs : tu vois d'un coup d'œil la zone qui marche." },
};
for (const [type, p] of Object.entries(PANELS)) Object.assign(p, { type, group: "Affichage", panel: true, output: "", outputs: [], fallback: {}, variadic: !!p.variadic, law: null, params: p.params ?? [] });
const isPanel = n => !!blocks[n.type].panel;
/** Le projet sans ses blocs d'affichage, pour l'assistant. */
const plain = () => { const shown = new Set(graph.nodes.filter(isPanel).map(n => n.id)); return { ...graph, nodes: graph.nodes.filter(n => !shown.has(n.id)), edges: graph.edges.filter(e => !shown.has(e.to)) }; };
const chosen = n => Array.isArray(n.params.vars) ? n.params.vars.filter(k => graph.variables.some(v => v.name === k)) : [];

function sliderRows(n) {
  const list = chosen(n), rows = list.map(k => {
    const v = graph.variables.find(v => v.name === k), field = el("input", { value: valueText(v), inputMode: v.unit ? "text" : "decimal", "aria-label": "Valeur de " + k });
    field.dataset.key = `${n.id}:var:${k}`;
    // Une variable qui sert de nombre de tirages, de faces… reste entière.
    const uses = new RegExp(`\\b${k}\\b`), int = graph.nodes.some(m => blocks[m.type].params.some(p => p.kind === "int" && uses.test(m.params[p.name])));
    const logs = n.params.log ?? [], log = logs.includes(k), ends = el("small", { className: "ends" });
    const bar = slider(field, k, { log, ends, ...(int ? { int, min: 1 } : log ? {} : v.value > 0 ? { min: 1e-9 } : {}) }, () => v.value, x => { v.value = x; return valueText(v); });
    field.oninput = () => { const ok = setValue(v, field.value); field.setAttribute("aria-invalid", !ok); if (ok) { changed({ redraw: false }); renderVariables(); } };
    field.onblur = () => { field.value = valueText(v); field.removeAttribute("aria-invalid"); };
    const drop = el("button", { className: "remove", "aria-label": `Retirer le curseur de ${k}`, title: "Retirer ce curseur ; la variable reste" }, "×");
    drop.onclick = () => { n.params.vars = list.filter(o => o !== k); if (n.params.log) n.params.log = n.params.log.filter(o => o !== k); changed(); };
    const scale = button("log", () => { n.params.log = log ? logs.filter(o => o !== k) : [...logs, k]; changed(); }, { className: "scale", disabled: !log && !(v.value > 0),
      title: v.value > 0 ? "Curseur logarithmique : chaque pas multiplie la valeur, pour passer vite de 0,01 à 1 000" : "Un curseur logarithmique demande une valeur positive" });
    scale.setAttribute("aria-pressed", log); scale.setAttribute("aria-label", "Curseur logarithmique pour " + k);
    return el("div", { className: "slide" }, el("b", {}, k), scale, field, drop, bar, ends);
  });
  const left = graph.variables.filter(v => !list.includes(v.name));
  const more = el("select", { "aria-label": "Ajouter un curseur" }, el("option", { value: "" }, "Ajouter un curseur…"), ...left.map(v => el("option", { value: "v:" + v.name }, v.name)), el("option", { value: "+" }, inside.length ? "Nouveau réglage" : "Nouvelle variable"));
  more.onchange = () => { n.params.vars = [...list, more.value === "+" ? newVariable().name : more.value.slice(2)]; changed(); };
  return [...rows, el("div", { className: "slide" }, more)];
}

const MOST = 8;
/** Le module que représente un seuil dans le plan complexe, ou null. Une constante est un module ; le seuil d'un test
 *  sur |z| aussi ; celui d'un test sur |z|² est le carré du module. */
const UNRELATED = "La condition n'a aucun lien avec X : elle ne change rien.";
function modulus(from, cut) {
  if (cut < 0) return null;
  if (!["threshold", "compare", "detect"].includes(from.type)) return cut;
  const e = graph.edges.find(e => e.to === from.id && e.port === 0), tested = e && node(e.from);
  return tested?.type !== "apply" ? null : tested.params.f === "abs" ? cut : tested.params.f === "abs2" ? Math.sqrt(cut) : null;
}
/** Ce qui est branché sur un Scope : nom, couleur (fixe pour chaque fil), résultat, ou pourquoi il n'est pas traçable.
 *  `cut` : la valeur d'un seuil (bloc Seuil, constante, test de détection, comparaison à une valeur fixe), tracée en barre. */
function traces(n) {
  return graph.edges.filter(e => e.to === n.id).slice(0, MOST).map((e, i) => {
    const r = source(e), from = node(e.from);
    const cut = !r || r.error ? null : r.detection ? r.detection.threshold : r.cut ?? (r.std === 0 && typeof r.mean === "number" ? r.mean : null);
    const why = cut !== null ? "" : !r ? "en attente" : r.error ? "en erreur" : r.vector ? (r.elements ? "" : "en attente") : r.complex ? "" : !r.plot?.cdf ? "pas de courbe" : "";
    return { name: from.name + (e.out ? ` ${blocks[from.type].outputs[e.out]}` : ""), color: `var(--c${((e.slot ?? i) % MOST) + 1})`, r, why, cut, edge: e, off: !!e.off, radius: cut === null ? null : modulus(from, cut) };
  });
}
const kindOf = t => t.why || t.off ? "" : t.cut !== null ? "cut" : t.r.complex ? "complex" : "real";
const span1 = of => of.length === 1 ? `élément ${of[0]}` : of.at(-1) - of[0] === of.length - 1 ? `éléments ${of[0]} à ${of.at(-1)}` : `éléments ${of.slice(0, 4).join(", ")}${of.length > 4 ? "…" : ""}`;
/** Le choix de ce qui est affiché vit sur le fil : `off` le masque en entier, `hide` liste les éléments masqués d'un vecteur. */
const masked = (edge, r) => Array.isArray(edge.hide) && r.of.every(i => edge.hide.includes(i));
function choices(n, big, t) {
  const box = (key, on, label, set) => {
    const i = el("input", { type: "checkbox", checked: on, "aria-label": "Afficher " + label });
    i.dataset.key = `${n.id}:show${big ? "+" : ""}:${t.edge.from}:${t.edge.out ?? 0}:${key}`;
    i.onchange = () => { set(i.checked); changed({ compute: false }); };
    return i;
  };
  const all = box("", !t.off, t.name, on => { if (on) delete t.edge.off; else t.edge.off = true; });
  if (t.off || t.why || t.cut !== null || !(t.r.elements?.length > 1)) return [all, null];
  const parts = t.r.elements.map(r => el("label", {}, box(r.of[0], !masked(t.edge, r), `${t.name}, ${span1(r.of)}`, on => {
    const hide = (t.edge.hide ?? []).filter(i => !r.of.includes(i));
    if (!on) hide.push(...r.of);
    if (hide.length) t.edge.hide = hide; else delete t.edge.hide;
  }), span1(r.of).replace(/^éléments? /, "")));
  return [all, el("div", { className: "parts" }, "Éléments", ...parts)];
}
/** Les courbes à tracer : une par loi, et pour un vecteur une par élément (les éléments de même loi ensemble), du plus clair au plus foncé. */
const curves = (list, kind) => list.filter(t => kindOf(t) === kind).flatMap(t => !t.r.vector ? [{ ...t, fade: 1 }]
  : t.r.elements.map((r, i, all) => ({ ...t, r, vector: t, part: `${t.name}, ${span1(r.of)}`, fade: all.length > 1 ? .4 + .6 * i / (all.length - 1) : 1 })).filter(c => !masked(t.edge, c.r)));
function scopeChart(list, view, big) {
  const W = big ? 348 : 336, H = big ? 260 : 190, L = 44, R = 10, T = 10, B = 22, cuts = list.filter(t => t.cut !== null), ok = curves(list, "real"), ps = ok.map(t => t.r.plot);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart scope", role: "img", "aria-label": "Distributions superposées : " + [...ok.map(t => t.name), ...cuts.map(caption)].join(", ") });
  // Une probabilité et une densité n'ont pas la même unité. Ensemble, on ramène les probabilités à une densité : P divisée par l'écart entre valeurs.
  const bars = ps.map(p => p.kind === "bars"), mixed = view === "y" && bars.some(Boolean) && !bars.every(Boolean);
  const gap = p => p.x.length > 1 ? Math.min(...p.x.slice(1).map((x, i) => x - p.x[i])) : 1;
  const ys = ps.map((p, i) => view === "cdf" ? p.cdf : mixed && bars[i] ? p.y.map(y => y / gap(p)) : p.y);
  const sticks = bars.map(d => d && view === "y"), wide = (p, i) => { const [u, v] = range(p), m = sticks[i] ? .4 * gap(p) : 0; return [u - m, v + m]; };
  const ends = [...ps.map(wide), ...cuts.map(t => ps.length ? [t.cut, t.cut] : [t.cut - 1, t.cut + 1])];
  const a = Math.min(...ends.map(e => e[0])), b = Math.max(...ends.map(e => e[1])), top = !ps.length ? 1 : view === "cdf" ? 1 : Math.max(...ys.flat()) * 1.05 || 1;
  const X = x => L + 8 + (x - a) / (b - a) * (W - L - R - 16), Y = y => H - B - y / top * (H - B - T), isP = view === "cdf" || bars.every(Boolean);
  if (ps.length) for (const t of ticks(0, top, 4)) s.append(svg("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), class: "gridline" }), svg("text", { x: L - 6, y: Y(t) + 4, "text-anchor": "end" }, isP ? pct(t) : fmt(t, 3)));
  for (const t of ticks(a, b, 5)) s.append(svg("text", { x: X(t), y: H - 6, "text-anchor": "middle" }, fmt(t)));
  // Une loi discrète en bâtons, plusieurs côte à côte ; les courbes passent devant.
  const many = sticks.filter(Boolean).length, slim = Math.min(12, .7 * Math.min(...ps.filter((_, i) => sticks[i]).map(gap)) * (X(1) - X(0)) / many);
  let rank = 0;
  ps.map((p, i) => [p, i]).sort((u, v) => sticks[v[1]] - sticks[u[1]]).forEach(([p, i]) => {
    if (sticks[i]) {
      const w = Math.max(1, slim), shift = slim > 1 ? (rank++ - (many - 1) / 2) * slim : 0;
      return s.append(svg("g", { style: `--series: ${ok[i].color}; opacity: ${ok[i].fade}` }, ...p.x.map((x, k) => svg("rect", { x: X(x) + shift - w / 2, y: Y(ys[i][k]), width: w > 3 ? w - 1 : w, height: Y(0) - Y(ys[i][k]), class: "bar" }))));
    }
    const pts = p.x.map((x, k) => [X(x), Y(ys[i][k])]), g = svg("g", { style: `--series: ${ok[i].color}; opacity: ${ok[i].fade}` });
    // Le cumul d'une loi discrète monte par marches.
    const line = view === "cdf" && bars[i] ? [[X(a), Y(0)], ...pts.flatMap(([x, y], k) => [[x, k ? pts[k - 1][1] : Y(0)], [x, y]]), [X(b), Y(1)]] : pts;
    g.append(svg("path", { class: "line", d: path(line) }));
    for (const [x, q] of view === "y" ? p.atoms ?? [] : []) g.append(svg("line", { x1: X(x), x2: X(x), y1: Y(0), y2: Y(Math.min(top, mixed || !isP ? top : q)), class: "atom" }));
    s.append(g);
  });
  // Les seuils : une barre sur toute la hauteur, avec sa valeur.
  cuts.forEach((t, i) => {
    const x = X(t.cut), left = x > W - 60;
    s.append(svg("line", { x1: x, x2: x, y1: T, y2: H - B, class: "cut", style: `--series: ${t.color}` }), svg("text", { x: x + (left ? -5 : 5), y: T + 9 + 13 * (i % 4), class: "cut-value", "text-anchor": left ? "end" : "start" }, fmt(t.cut)));
  });
  const cross = svg("line", { y1: T, y2: H - B, class: "cross", visibility: "hidden" });
  s.append(svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" }), cross);
  // Valeur de chaque courbe à cet endroit ; entre deux valeurs, une loi discrète vaut 0 (ou garde son cumul).
  const at = (i, x) => {
    const p = ps[i], y = ys[i];
    let k = p.x.findIndex(v => v > x); if (k < 0) k = p.x.length;
    if (bars[i]) { if (view === "cdf") return k ? y[k - 1] : 0; const near = p.x.reduce((m, v, j) => Math.abs(v - x) < Math.abs(p.x[m] - x) ? j : m, 0); return Math.abs(p.x[near] - x) <= gap(p) * 1e-6 ? y[near] : 0; }
    if (!k || k === p.x.length) return view === "cdf" ? +(k > 0) : 0;
    return y[k - 1] + (y[k] - y[k - 1]) * (x - p.x[k - 1]) / (p.x[k] - p.x[k - 1]);
  };
  // D'un vecteur, la bulle ne donne que l'élément dont la courbe est la plus proche.
  const near = (x, y) => { const best = new Map(); ok.forEach((t, i) => { const k = t.vector ?? t, far = Math.abs(Y(at(i, x)) - y); if (!best.has(k) || far < best.get(k)[1]) best.set(k, [i, far]); }); return [...best.values()].map(([i]) => i); };
  const tip = $("#tip");
  s.addEventListener("pointermove", e => {
    if (e.buttons) return;
    const box = s.getBoundingClientRect(), px = (e.clientX - box.x) * W / box.width;
    let x = Math.min(b, Math.max(a, a + (px - L - 8) / (W - L - R - 16) * (b - a)));
    const snaps = ps.flatMap((p, i) => bars[i] ? p.x : []);       // s'accroche aux valeurs des lois discrètes
    if (snaps.length) { const near = snaps.reduce((m, v) => Math.abs(v - x) < Math.abs(m - x) ? v : m); if (bars.every(Boolean) || Math.abs(X(near) - px) < 6) x = near; }
    cross.setAttribute("x1", X(x)); cross.setAttribute("x2", X(x)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren((view === "cdf" ? "P(X ≤ x), x = " : "x = ") + fmt(x), ...near(x, (e.clientY - box.y) * H / box.height).map(i => el("div", { className: "key" }, swatch(ok[i]), el("span", {}, ok[i].part ?? ok[i].name), el("b", {}, isP ? pct(at(i, x)) : fmt(at(i, x), 3)))),
      ...cuts.map(t => el("div", { className: "key" }, swatch(t), el("span", {}, t.note ?? t.name + ", seuil"), el("b", {}, fmt(t.cut)))));
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8) + "px";
  });
  s.addEventListener("pointerleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
  s.mixed = mixed;
  return s;
}
const tint = t => t.fade < 1 ? `color-mix(in srgb, ${t.color} ${Math.round(t.fade * 100)}%, var(--surface))` : t.color;
/** Lois complexes : leurs nuages de points superposés dans le plan, avec leur moyenne. Même échelle sur les deux axes. */
function scopePlane(list, big, { map, mark, line } = {}) {
  const W = big ? 348 : 336, H = 300, m = { l: 46, r: 10, t: 10, b: 24 }, ok = curves(list, "complex"), shown = Math.min(big ? 600 : 300, Math.ceil((big ? 2400 : 1200) / ok.length));
  const pts = ok.map(t => t.r.plot.x.slice(0, shown).map((x, i) => [x, t.r.plot.y[i]])), all = pts.flat();
  const rings = list.filter(t => t.radius !== null), far = 1.04 * Math.max(0, ...rings.map(t => t.radius)), rim = rings.length ? [-far, far] : []; if (map) rim.push(map.x, map.x + map.side); const rimY = map ? [map.y, map.y + map.side] : rim;
  const { k, X, Y } = plane({ x: [...all.map(p => p[0]), ...rim], y: [...all.map(p => p[1]), ...rimY] }, W, H, m);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart scope", role: "img", "aria-label": "Nuages de points superposés dans le plan complexe : " + ok.map(t => t.name).join(", ") });
  const inv = (v, o) => (v - o) / k;
  for (const t of ticks(inv(m.l, X(0)), inv(W - m.r, X(0)), 5)) s.append(svg("line", { x1: X(t), x2: X(t), y1: m.t, y2: H - m.b, class: t ? "gridline" : "axis" }), svg("text", { x: X(t), y: H - 7, "text-anchor": "middle" }, fmt(t)));
  for (const t of ticks(-inv(H - m.b, Y(0)), -inv(m.t, Y(0)), 5)) s.append(svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: t ? "gridline" : "axis" }), svg("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, fmt(t) + (t ? " i" : "")));
  // Fond : A ou B, le plus probable à cet endroit, d'autant plus marqué que c'est net. Les cases voisines de même teinte sont réunies.
  if (map) {
    const step = map.side / map.n, tone = p => p === null ? 0 : Math.round((p - .5) * 10);
    for (let j = 0; j < map.n; j++) for (let i = 0, to; i < map.n; i = to) {
      const t = tone(map.p[j * map.n + i]);
      for (to = i + 1; to < map.n && tone(map.p[j * map.n + to]) === t;) to++;
      if (t) s.append(svg("rect", { x: X(map.x + i * step), y: Y(map.y + (j + 1) * step), width: (to - i) * step * k + .3, height: step * k + .3, style: `fill: var(--c${t > 0 ? 1 : 2}); opacity: ${.05 * Math.abs(t)}` }));
    }
  }
  if (line) {          // tous les z dont la projection dans cette direction vaut line.at
    const c = Math.cos(line.angle), d = Math.sin(line.angle), L = 2 * (W + H) / k, id = "cut" + Math.random().toString(36).slice(2);
    s.append(svg("clipPath", { id }), svg("line", { x1: X(line.at * c - L * d), y1: Y(line.at * d + L * c), x2: X(line.at * c + L * d), y2: Y(line.at * d - L * c), class: "cut", style: "--series: var(--ink-2)", "clip-path": `url(#${id})` }));
    s.querySelector("clipPath").append(svg("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b }));
  }
  // Un point de chaque nuage à tour de rôle : aucun ne recouvre les autres.
  const dots = [];
  for (let i = 0; i < shown; i++) pts.forEach((cloud, j) => { if (cloud[i]) { const [x, y] = cloud[i], e = svg("circle", { cx: X(x), cy: Y(y), r: 2.2, class: "dot", style: `--series: ${tint(ok[j])}` }); dots.push({ x, y, e, t: ok[j] }); s.append(e); } });
  for (const t of ok) s.append(svg("circle", { cx: X(t.r.mean[0]), cy: Y(t.r.mean[1]), r: 5, class: "bead", style: `--series: ${tint(t)}` }));
  if (mark) s.append(svg("circle", { cx: X(mark[0]), cy: Y(mark[1]), r: 6, class: "mark" }));
  // Une valeur réelle est un module : le cercle de tous les points à cette distance de zéro.
  rings.forEach((t, i) => {
    const a = Math.PI * (.25 + .5 * (i % 4)), R = t.radius * k;
    s.append(svg("circle", { cx: X(0), cy: Y(0), r: R, class: "cut", fill: "none", style: `--series: ${t.color}` }), svg("text", { x: X(0) + R * Math.cos(a) * .94, y: Y(0) - R * Math.sin(a) * .94 + 4, class: "cut-value", "text-anchor": "middle" }, `|z| = ${fmt(t.radius)}`));
  });
  const tip = $("#tip"); let hot = null;
  s.addEventListener("pointermove", e => {
    if (e.buttons) return;
    const r = s.getBoundingClientRect(), x = (e.clientX - r.x) * W / r.width, y = (e.clientY - r.y) * H / r.height, away = d => Math.hypot(X(d.x) - x, Y(d.y) - y);
    hot?.e.classList.remove("hot"); hot = dots.reduce((a, b) => away(b) < away(a) ? b : a); hot.e.classList.add("hot");
    tip.replaceChildren(el("div", { className: "key" }, swatch(hot.t), el("span", {}, hot.t.part ?? hot.t.name)), el("b", {}, mean({ complex: true, mean: [hot.x, hot.y] })), "module " + fmt(Math.hypot(hot.x, hot.y)));
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8) + "px";
  });
  s.addEventListener("pointerleave", () => { tip.hidden = true; hot?.e.classList.remove("hot"); hot = null; });
  return s;
}
const caption = t => t.name + (!t.why && t.cut === null && t.r.vector ? size(t.r) : "") + (t.why ? ` (${t.why})` : t.cut !== null ? `${/seuil/i.test(t.name) ? " :" : " : seuil"} ${fmt(t.cut)}` : "");
const size = r => { const n = r.elements.reduce((s, e) => s + e.of.length, 0); return n < r.dim ? ` (${r.elements.length} éléments sur ${r.dim})` : r.elements.length === 1 ? ` (${r.dim} éléments de même loi)` : ` (${r.dim} éléments)`; };
/** Un graphique pour les lois réelles et les seuils, un pour les complexes : leurs axes n'ont rien en commun. */
function scopeCharts(n, big) {
  const every = traces(n), list = every.filter(t => !t.off), has = kind => curves(list, kind).length > 0, complex = has("complex"), several = list.some(t => !t.why && t.r?.elements?.length > 1);
  const real = has("real") || list.some(t => t.cut !== null && !(complex && t.radius !== null));
  const s = real && scopeChart(list, n.params.view ?? "y", big);
  return [...(s ? [s] : []), ...(complex ? [scopePlane(list, big)] : []),
    ...(!s && !complex && list.every(t => !t.why) ? [el("p", {}, "Tout est masqué : coche ce que tu veux voir.")] : []),
    el("div", { className: "keys" }, ...every.flatMap(t => { const [box, parts] = choices(n, big, t); return [el("label", { className: "key" + (t.cut !== null ? " bar" : "") + (t.off ? " off" : "") }, box, swatch(t), el("span", {}, complex && t.radius !== null ? (real ? caption(t) + `, module ${fmt(t.radius)}` : `${t.name} : module ${fmt(t.radius)}`) : caption(t))), ...(parts ? [parts] : [])]; })),
    ...(s ? noteOf(s) : []), ...(complex ? [el("p", {}, "Plan complexe : un point par tirage, le gros point est la moyenne. "
      + (list.some(t => t.radius !== null) ? "Le cercle réunit toutes les valeurs de ce module." : "Branche une constante pour tracer le cercle des valeurs de ce module."))] : []), ...(several ? [el("p", {}, "Vecteur : une couleur, un tracé par élément, du plus clair (le premier) au plus foncé (le dernier).")] : [])];
}
const swatch = t => { const i = el("i"); i.style.background = t.color; return i; };
const noteOf = s => s.mixed ? [el("p", {}, "Lois discrètes et continues ensemble : les probabilités sont divisées par l'écart entre deux valeurs, pour partager la même échelle.")] : [];
function showScope(n, box) {
  box.replaceChildren(...(traces(n).length ? scopeCharts(n, false) : [el("p", {}, "Branche ici les sorties des blocs à comparer.")]));
}
function inspectScope(n) {
  const all = traces(n), ok = all.filter(t => !t.why && !t.off);
  if (!all.length) return [el("p", {}, "Branche les sorties des blocs à comparer.")];
  const rows = ok.flatMap(t => t.cut === null && t.r.vector ? t.r.elements.filter(e => !masked(t.edge, e)).map(e => [`${t.name}, ${span1(e.of)}`, t.r.complex ? mean({ complex: true, mean: e.mean }) : fmt(e.mean), fmt(e.std), t.r.complex ? "–" : fmt(e.median)]) : [row(t)]);
  function row({ name, r, cut }) { return cut !== null ? [name, fmt(cut), "seuil", ""] : r.complex ? [name, mean(r), fmt(r.std), "–"] : [name, fmt(r.mean), fmt(r.std), fmt(r.quantiles[2][1])]; }
  return [...scopeCharts(n, true), ...(rows.length ? [el("div", { className: "scroll" }, table(["", "Moyenne 𝔼", "Écart-type", "Médiane"], rows))] : [])];
}

// --- Scope d'une loi : toutes ses courbes et ses nombres clés -----------------------------
const FACES = {
  pdf: { title: d => d.sticks ? "Probabilité de chaque valeur" : "Densité (PDF)", note: d => d.sticks ? "La hauteur est la probabilité de cette valeur." : "L'aire sous la courbe entre deux valeurs est la probabilité de tomber entre elles." },
  cdf: { title: () => "Répartition (CDF)", note: () => "P(X ≤ x) : la chance de ne pas dépasser x." },
  tail: { title: () => "Queue : P(X > x), échelle log", note: () => "Pour lire les événements rares. Une droite : queue exponentielle. Une courbe qui s'aplatit : queue lourde." },
  quantiles: { title: () => "Quantiles", note: () => "La valeur sous laquelle on tombe avec la probabilité p." },
  hazard: { title: () => "Taux de risque", note: d => d.sticks ? "La chance de s'arrêter à x, sachant qu'on est arrivé jusque-là." : "Si X est une durée : le risque que ça s'arrête maintenant, sachant que ça dure encore. Plat : sans mémoire. Montant : usure." },
};
function profileChart(d, face, big) {
  const W = big ? 348 : 336, H = big ? 230 : 190, L = 50, R = 12, T = 10, B = big ? 36 : 22, log = face === "tail", color = "--series: var(--c1)";
  const even = d.x.map((x, i) => [x, d[face]?.[i]]);
  let pts = face === "cdf" && !d.sticks ? d.edges.map((x, i) => [x, d.cdf[i]]) : face === "tail" ? d.tail[0].map((x, i) => [x, d.tail[1][i]]) : face === "quantiles" ? d.quantiles[0].map((p, i) => [p, d.quantiles[1][i]]) : even;
  pts = pts.filter(q => q[1] !== null && (!log || q[1] > 0));
  if (!pts.length) return el("p", {}, "Rien à tracer.");
  const sticks = d.sticks && ["pdf", "hazard"].includes(face), steps = d.sticks && ["cdf", "tail", "quantiles"].includes(face), xs = pts.map(q => q[0]), ys = pts.map(q => q[1]), atoms = face === "pdf" ? d.atoms ?? [] : [];
  const gap = sticks && xs.length > 1 ? Math.min(...xs.slice(1).map((x, i) => x - xs[i])) : 1;
  let a = Math.min(...xs, ...atoms.map(q => q[0])), b = Math.max(...xs, ...atoms.map(q => q[0]));
  if (sticks || a === b) { a -= gap * .5; b += gap * .5; }
  if (face === "quantiles") [a, b] = [0, 1];
  const v = y => log ? Math.log10(y) : y, sure = ["cdf"].includes(face) || d.sticks && face === "hazard";
  // Une densité infinie au bord (gamma de petite forme) n'écrase pas le reste.
  const sorted = [...ys].sort((p, q) => p - q), usual = sorted[Math.floor(sorted.length * .97)], cap = face === "pdf" && !d.sticks && sorted.at(-1) > 5 * usual ? 2.5 * usual : sorted.at(-1);
  const lo = log ? Math.floor(v(sorted[0])) : face === "quantiles" ? sorted[0] : 0, hi = log ? 0 : sure ? 1 : face === "quantiles" ? cap : cap * 1.06 || 1, tall = hi - lo || 1;
  const X = x => L + (x - a) / (b - a) * (W - L - R), Y = y => H - B - (Math.min(hi, Math.max(lo, v(y))) - lo) / tall * (H - T - B), foot = H - B;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart scope", role: "img", "aria-label": FACES[face].title(d) });
  const marks = log ? Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).filter(k => (k - hi) % Math.ceil((hi - lo) / 6 || 1) === 0) : ticks(lo, hi, 4);
  for (const t of marks) { const y = log ? 10 ** t : t; s.append(svg("line", { x1: L, x2: W - R, y1: Y(y), y2: Y(y), class: "gridline" }), svg("text", { x: L - 6, y: Y(y) + 4, "text-anchor": "end" }, log ? (t ? `10${[...String(t)].map(c => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]).join("")}` : "1") : sure || sticks ? pct(t) : fmt(t, 3))); }
  for (const t of ticks(a, b, 5)) s.append(svg("text", { x: X(t), y: foot + 16, "text-anchor": "middle" }, fmt(t, 3)));
  if (big) s.append(svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, face === "quantiles" ? "p" : "x"));
  const g = svg("g", { style: color });
  if (sticks) { const w = Math.max(1, Math.min(16, .7 * (X(gap) - X(0)))); g.append(...pts.map(([x, y]) => svg("rect", { x: X(x) - w / 2, y: Y(y), width: w, height: foot - Y(y), class: "bar" }))); }
  else {
    const line = pts.map(([x, y]) => [X(x), Y(y)]), first = face === "cdf" ? Y(0) : face === "tail" ? Y(1) : line[0][1];
    const drawn = !steps ? line : face === "quantiles" ? line.flatMap(([x, y], i) => i ? [[x, line[i - 1][1]], [x, y]] : [[x, y]]) : line.flatMap(([x, y], i) => [[x, i ? line[i - 1][1] : first], [x, y]]);
    if (face === "pdf") g.append(svg("path", { class: "area", d: path([[line[0][0], foot], ...line, [line.at(-1)[0], foot]]) + "Z" }));
    g.append(svg("path", { class: "line", d: path(drawn) }));
    for (const [x, p] of atoms) g.append(svg("line", { x1: X(x), x2: X(x), y1: foot, y2: T, class: "atom" }), svg("text", { x: X(x) + 5, y: T + 9 }, pct(p)));
  }
  s.append(g, svg("line", { x1: L, x2: W - R, y1: foot, y2: foot, class: "axis" }));
  // Moyenne et médiane, sur la densité.
  if (face === "pdf") for (const [x, name, dash] of [[d.mean, "𝔼", ""], [d.median, "médiane", "3 3"]]) if (x !== null && x >= a && x <= b) s.append(svg("line", { x1: X(x), x2: X(x), y1: T, y2: foot, class: "guide", style: `stroke-dasharray: ${dash || "none"}` }, svg("title", {}, name)));
  const cross = svg("circle", { r: 4, class: "bead", visibility: "hidden", style: color }); s.append(cross);
  s.addEventListener("pointermove", e => {
    if (e.buttons) return;
    const box = s.getBoundingClientRect(), px = (e.clientX - box.x) * W / box.width, i = pts.reduce((m, q, j) => Math.abs(X(q[0]) - px) < Math.abs(X(pts[m][0]) - px) ? j : m, 0), [x, y] = pts[i];
    cross.setAttribute("cx", X(x)); cross.setAttribute("cy", Y(y)); cross.setAttribute("visibility", "visible");
    tipAt(e, face === "quantiles" ? `p = ${fmt(x, 3)} : ${fmt(y)}` : `x = ${fmt(x)} : ${sure || sticks || log ? pct(y) : fmt(y, 3)}`);
  });
  s.addEventListener("pointerleave", () => { $("#tip").hidden = true; cross.setAttribute("visibility", "hidden"); });
  return s;
}
/** Ce qui est branché sur ce bloc : [résultat, message s'il n'y a rien à montrer]. */
function profiled(n) {
  const wired = graph.edges.some(e => e.to === n.id), r = results[n.id];
  return !wired ? [null, el("p", {}, "Branche ici la distribution à étudier.")] : !r ? [null, el("p", {}, "En attente du calcul.")] : r.error ? [null, el("div", { className: "error" }, r.error)] : [r.profile, null];
}
const shapeWords = d => {
  if (d.skew === null || d.kurtosis === null) return "Queue trop lourde pour que l'asymétrie et la kurtosis existent toutes les deux.";
  const lean = Math.abs(d.skew) < .1 ? "À peu près symétrique" : d.skew > 0 ? "Étirée vers les grandes valeurs" : "Étirée vers les petites valeurs";
  return `${lean} ; ${Math.abs(d.kurtosis - 3) < .15 ? "queues comparables à celles d'une gaussienne" : d.kurtosis > 3 ? "plus de valeurs extrêmes qu'une gaussienne" : "moins de valeurs extrêmes qu'une gaussienne"}.`;
};
function showProfile(n, box) {
  const [d, message] = profiled(n);
  if (!d) return box.replaceChildren(message);
  const one = (l, v) => el("span", {}, l + " ", el("b", {}, fmt(v)));
  box.replaceChildren(profileChart(d, n.params.view ?? "pdf", false), el("div", { className: "mean" }, el("span", { className: "facts" }, one("𝔼", d.mean), one("σ", d.std), one("médiane", d.median)), way(d)));
}
function inspectProfile(n) {
  const [d, message] = profiled(n);
  if (!d) return [message];
  const first = n.params.view ?? "pdf", order = [first, ...Object.keys(FACES).filter(k => k !== first)], ends = d.support.map((v, i) => v === null ? (i ? "+∞" : "−∞") : fmt(v));
  const none = d.exact ? "infini ou non défini" : "—", show = v => v === null ? none : fmt(v);
  return [el("p", {}, `${{ point: "Un nombre fixe", discrete: "Loi discrète", continuous: "Loi continue", mixed: "Loi mixte (continue, avec des valeurs isolées)" }[d.nature]}, ${d.exact ? "calcul exact" : "simulée"}. `, d.std ? shapeWords(d) : ""),
    ...order.flatMap(k => [el("h2", {}, FACES[k].title(d)), profileChart(d, k, true), ...(k === "pdf" ? [el("p", {}, "Trait plein : 𝔼. Pointillés : médiane.")] : []), el("p", {}, FACES[k].note(d))]),
    el("h2", {}, "Nombres clés"), table(["", "Valeur"], [["Moyenne 𝔼", show(d.mean)], ["Écart-type σ", show(d.std)], ["Variance", show(d.std === null ? null : d.std ** 2)], ["Médiane", show(d.median)], ["Mode (le plus probable)", d.mode === null ? "pas de pic unique" : fmt(d.mode)],
      ["Écart interquartile", show(d.iqr)], ["Asymétrie", d.std ? show(d.skew) : "—"], ["Kurtosis (gaussienne : 3)", d.std ? show(d.kurtosis) : "—"], [d.sticks ? "Entropie (bits)" : "Entropie différentielle (bits)", d.entropy === null ? "—" : fmt(d.entropy)],
      [d.exact ? "Valeurs possibles" : "Valeurs tirées", `${ends[0]} à ${ends[1]}`]]),
    el("h2", {}, "Quantiles"), table(["p", "P(X ≤ x) = p pour x ="], d.levels.map(([p, x]) => [pct(p), fmt(x)])),
    el("div", { className: "actions" }, button("Télécharger les courbes (CSV)", () => {
      const rows = d.sticks ? d.x.map((x, i) => [x, d.pdf[i], d.cdf[i]]) : d.x.map((x, i) => [x, d.pdf[i], (d.cdf[i] + d.cdf[i + 1]) / 2]);
      download([`x,${d.sticks ? "probabilite" : "densite"},repartition`, ...rows.map(q => q.join(","))].join("\n") + "\n", n.name + ".csv", "text/csv");
    }))];
}

// --- Courbe : un résultat selon une variable --------------------------------------------
const STATS = { mean: "moyenne", std: "écart-type", median: "médiane" };
const has = k => graph.variables.some(v => v.name === k);
const valueOf = k => graph.variables.find(v => v.name === k)?.value;
const dB = k => /snr|rsb|db$/i.test(k);
/** Cette variable compte-t-elle des choses (tirages, faces…) ? Alors elle reste entière. */
const whole1 = k => { const uses = new RegExp(`\\b${k}\\b`); return graph.nodes.some(m => blocks[m.type].params.some(p => p.kind === "int" && uses.test(m.params[p.name]))); };
function rangeFor(k) {
  const v = valueOf(k);
  if (dB(k)) return { from: Math.min(-10, v - 5), to: Math.max(20, v + 5), log: "" };
  if (whole1(k)) return { from: 1, to: Math.max(10, 3 * v), log: "" };
  if (v > 0 && v < .1) return { from: +(v / 100).toPrecision(3), to: Math.min(.5, +(v * 100).toPrecision(3)), log: "1" };
  if (v > 0) return { from: v < 1 ? .05 : 0.1, to: v < 1 ? .95 : 3 * v, log: "" };
  return { from: v - 5, to: v + 5, log: "" };
}
/** « 0,1 ; 0,01 » ou « 0.1, 0.01 » : la virgule sépare seulement si elle ne peut pas être décimale. */
function listOf(text) {
  const t = String(text ?? "").trim(), parts = t.includes(";") ? t.split(";") : /,\s|\s/.test(t) ? t.split(/,\s+|\s+/) : t.includes(".") || (t.match(/,/g) ?? []).length > 1 ? t.split(",") : [t];
  return [...new Set(parts.map(numeric).filter(v => typeof v === "number"))].slice(0, MOST);
}
/** Combien de nombres le moteur lira dans ce texte (même règle que processes._measures). */
function countOf(text) {
  const t = String(text).replaceAll("\n", ";").trim(), many = (t.match(/,/g) ?? []).length;
  return (t.includes(";") ? t.split(";") : /\s/.test(t) ? t.split(/,?\s+/) : t.includes(".") || many !== 1 ? t.split(",") : [t]).filter(v => v.trim().replace(/,$/, "")).length;
}
const wiredTo = n => graph.edges.filter(e => e.to === n.id).slice(0, MOST);
/** Le résultat d'un bloc est-il une probabilité ? */
const isChance = e => node(e.from).type === "conditional" && e.out === 1 || blocks[node(e.from).type].percent || ["logic", "tolerance", "strength", "detect", "compare", "roc", "likelihood", "power", "bernoulli", "logistic", "naive_bayes"].includes(node(e.from).type) || node(e.from).type === "joint" && node(e.from).params.measure === "explained";
/** Un nombre unique : rien à choisir entre moyenne, écart-type et médiane. */
const isNumber = e => isChance(e) || source(e)?.metric !== undefined || ["threshold", "distance", "qq", "joint"].includes(node(e.from).type);
const statOf = n => wiredTo(n).every(isNumber) ? "mean" : n.params.stat ?? "mean";

/** Les champs d'un bloc « Courbe de réponse » ou « Surface de réponse ». */
function fieldsOf(n) {
  const p = n.params, row = (label, ...inputs) => el("label", { className: "param wide" }, el("span", {}, label), ...inputs);
  const choose = (key, label, options, value, set) => {
    const s = el("select", {}, ...options.map(([v, l]) => el("option", { value: v }, l)));
    s.value = value; s.dataset.key = `${n.id}:${key}`; s.onchange = () => { set(s.value); changed(); };
    return row(label, s);
  };
  const field = (key, value, label) => {
    const i = el("input", { value, inputMode: key === "values" ? "text" : "decimal", "aria-label": label });
    i.dataset.key = `${n.id}:${key}`;
    i.oninput = () => {
      const v = key === "values" ? i.value : numeric(i.value), ok = key === "values" ? listOf(v).length > 0 : typeof v === "number";
      i.setAttribute("aria-invalid", !ok);
      if (ok) { p[key] = v; changed({ redraw: false }); }
    };
    return i;
  };
  const range = (from, to, log) => el("div", { className: "param span" }, el("label", {}, "de ", field(from, p[from], "Début")), el("label", {}, "à ", field(to, p[to], "Fin")),
    (() => { const s = el("select", { "aria-label": "Échelle" }, el("option", { value: "" }, "linéaire"), el("option", { value: "1" }, "logarithmique")); s.value = p[log] ? "1" : ""; s.dataset.key = `${n.id}:${log}`; s.onchange = () => { p[log] = s.value; changed(); }; return s; })());
  return { row, choose, field, range };
}
function curveRows(n) {
  const p = n.params, names = graph.variables.map(v => v.name), { row, choose, field, range } = fieldsOf(n);
  const out = [choose("x", "Selon la variable", [...(has(p.x) ? [] : [["", names.length ? "Choisir…" : "Ajoute d'abord une variable"]]), ...names.map(k => [k, k])], has(p.x) ? p.x : "", k => { p.x = k; if (p.by === k) p.by = ""; Object.assign(p, rangeFor(k)); })];
  if (!has(p.x)) return out;
  out.push(range("from", "to", "log"));
  if (names.length > 1) out.push(choose("by", "Une courbe par valeur de", [["", "aucune"], ...names.filter(k => k !== p.x).map(k => [k, k])], has(p.by) ? p.by : "", k => {
    p.by = k; if (!k) return;
    const v = valueOf(k), all = dB(k) ? [v - 5, v, v + 5] : v > 0 && v < .1 ? [v * 10, v, v / 10] : whole1(k) ? [Math.max(1, Math.round(v / 2)), v, 2 * v] : v ? [v / 2, v, 2 * v] : [-1, 0, 1];
    p.values = all.map(x => String(+x.toPrecision(3)).replace(".", ",")).join(" ; ");
  }));
  if (has(p.by)) out.push(row("Valeurs, séparées par ;", field("values", p.values ?? "", "Valeurs de " + p.by)));
  if (wiredTo(n).some(e => !isNumber(e))) out.push(choose("stat", "Tracer", Object.entries(STATS), p.stat ?? "mean", k => { p.stat = k; }));
  return out;
}

// --- Carte : un résultat selon deux variables ----------------------------------------------
const CELLS = 20;
function mapRows(n) {
  const p = n.params, names = graph.variables.map(v => v.name), { choose, range } = fieldsOf(n), out = [];
  const axis = (key, label, from, to, log, other) => {
    out.push(choose(key, label, [...(has(p[key]) ? [] : [["", names.length > 1 ? "Choisir…" : "Il faut deux variables"]]), ...names.filter(k => k !== p[other]).map(k => [k, k])], has(p[key]) ? p[key] : "", k => { p[key] = k; const r = rangeFor(k); p[from] = r.from; p[to] = r.to; p[log] = r.log; }));
    if (has(p[key])) out.push(range(from, to, log));
  };
  axis("x", "De gauche à droite", "from", "to", "log", "y"); axis("y", "De bas en haut", "low", "high", "ylog", "x");
  if (wiredTo(n).some(e => !isNumber(e))) out.push(choose("stat", "Colorer selon", Object.entries(STATS), p.stat ?? "mean", k => { p.stat = k; }));
  return out;
}
function mapPlan(n) {
  const p = n.params, wires = wiredTo(n).slice(0, 1);
  if (!has(p.x) || !has(p.y) || p.x === p.y || !wires.length) return null;
  const axis = (a, b, log, int) => {
    if (!(+a < +b)) return "Le début doit être plus petit que la fin.";
    if (log && +a <= 0) return "Une échelle logarithmique demande un début plus grand que 0.";
    return [...new Set(Array.from({ length: CELLS + 1 }, (_, i) => { const v = log ? a * (b / a) ** (i / CELLS) : +a + (b - a) * i / CELLS; return int ? Math.round(v) : +v.toPrecision(10); }))];
  };
  const xs = axis(p.from, p.to, p.log, whole1(p.x)), ys = axis(p.low, p.high, p.ylog, whole1(p.y));
  if (typeof xs === "string" || typeof ys === "string") return { problem: typeof xs === "string" ? xs : ys };
  const free = new Set([p.x, p.y]), print = C.causes({ ...graph, variables: graph.variables.map(v => free.has(v.name) ? { ...v, value: "·" } : v) }, root.custom);
  return { key: JSON.stringify([p.x, p.y, xs, ys, wires[0].out ?? 0, print[wires[0].from]]), xs, ys, by: p.y, nodes: [outKey(wires[0].from, wires[0].out)], wires };
}
/** D'abord un point sur cinq, puis toute la grille ; chaque case prend la valeur du point calculé le plus proche. */
function mapPoints(plan, s) {
  for (const step of [5, 1]) {
    const some = l => l.filter((_, i) => i % step === 0), left = some(plan.ys).flatMap(z => some(plan.xs).filter(x => !s.rows.has(spot(z, x))).map(x => [z, x]));
    if (left.length) return left;
  }
  return [];
}
function mapParts(n, big) {
  const plan = mapPlan(n), p = n.params;
  if (!plan) return [el("p", {}, wiredTo(n).length ? "Choisis deux variables." : "Branche ici le résultat à colorer.")];
  if (plan.problem) return [el("div", { className: "error" }, plan.problem)];
  const s = sweeps[n.id], stat = statOf(n), id = plan.nodes[0], live = s?.key === plan.key ? s : null;
  const got = live ? [...live.rows].map(([k, row]) => { const cut = k.lastIndexOf("|"); return [+k.slice(0, cut), +k.slice(cut + 1), row[id]]; }) : [], good = got.filter(([, , r]) => r && !r.error && r[stat] !== null);
  if (!good.length) return [got.length && live.done ? el("div", { className: "error" }, got[0][2].error ?? "Rien à colorer.") : el("p", {}, "Calcul de la surface…")];
  const { xs, ys } = plan, W = 348, H = 290, L = 50, B = 38, T = 6, w = (W - L - 6) / xs.length, h = (H - B - T) / ys.length;
  const values = good.map(g => g[2][stat]), share = isChance(plan.wires[0]), lo = Math.min(...values), hi = Math.max(...values), show = v => share ? pct(v) : fmt(v, 3), at = new Map(good.map(([z, x, r]) => [spot(z, x), r[stat]]));
  const step = live.done || got.length > 40 ? 1 : 5, near = (i, l) => Math.min(l.length - 1, Math.round(i / 5) * 5), cell = (i, j) => at.get(spot(ys[j], xs[i])) ?? at.get(spot(ys[near(j, ys)], xs[near(i, xs)]));
  const c = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart scope map", role: "img", "aria-label": `${node(plan.wires[0].from).name} selon ${p.x} et ${p.y}` }), X = i => L + i * w, Y = j => H - B - (j + 1) * h;
  const goal = numeric(p.goal ?? "");
  ys.forEach((y, j) => xs.forEach((x, i) => {
    const v = cell(i, j);
    c.append(svg("rect", { x: X(i).toFixed(2), y: Y(j).toFixed(2), width: (w + .4).toFixed(2), height: (h + .4).toFixed(2), style: v === undefined ? "fill: none" : `fill: color-mix(in oklab, var(--complex) ${Math.round(100 * (v - lo) / (hi - lo || 1))}%, var(--mid))` }));
  }));
  if (typeof goal === "number") ys.forEach((y, j) => xs.forEach((x, i) => {      // la ligne où le résultat passe par la valeur voulue
    const v = cell(i, j), a = cell(i + 1, j), b = cell(i, j + 1);
    if (i + 1 < xs.length && a !== undefined && (v >= goal) !== (a >= goal)) c.append(svg("line", { x1: X(i + 1), x2: X(i + 1), y1: Y(j), y2: Y(j) + h, class: "border" }));
    if (j + 1 < ys.length && b !== undefined && (v >= goal) !== (b >= goal)) c.append(svg("line", { x1: X(i), x2: X(i) + w, y1: Y(j), y2: Y(j), class: "border" }));
  }));
  const digits = l => Math.min(8, Math.max(3, Math.ceil(Math.log10(Math.max(...l.map(Math.abs)) / (l.at(-1) - l[0]))) + 3));      // assez de chiffres pour distinguer 19,95 de 20,05
  for (let k = 0; k < 5; k++) { const i = Math.round(k / 4 * (xs.length - 1)); if (k && i === Math.round((k - 1) / 4 * (xs.length - 1))) continue; c.append(svg("text", { x: X(i) + w / 2, y: H - 22, "text-anchor": "middle" }, fmt(xs[i], digits(xs)))); }
  for (let k = 0; k < 5; k++) { const j = Math.round(k / 4 * (ys.length - 1)); if (k && j === Math.round((k - 1) / 4 * (ys.length - 1))) continue; c.append(svg("text", { x: L - 5, y: Y(j) + h / 2 + 4, "text-anchor": "end" }, fmt(ys[j], digits(ys)))); }
  c.append(svg("text", { x: (L + W) / 2, y: H - 5, "text-anchor": "middle" }, `${p.x} · en hauteur : ${p.y}`));
  const place = (l, v, log) => { const u = log ? Math.log : t => t; return (u(v) - u(l[0])) / (u(l.at(-1)) - u(l[0])) * (l.length - 1); }, i0 = place(xs, +valueOf(p.x), p.log), j0 = place(ys, +valueOf(p.y), p.ylog);
  if (i0 >= 0 && i0 <= xs.length - 1 && j0 >= 0 && j0 <= ys.length - 1) c.append(svg("circle", { cx: X(i0) + w / 2, cy: Y(j0) + h / 2, r: 5, class: "here" }));
  c.addEventListener("pointermove", e => {
    const b = c.getBoundingClientRect(), i = Math.floor(((e.clientX - b.x) * W / b.width - L) / w), j = Math.floor((H - B - (e.clientY - b.y) * H / b.height) / h);
    if (e.buttons || i < 0 || j < 0 || i >= xs.length || j >= ys.length) return void ($("#tip").hidden = true);
    const v = cell(i, j); if (v !== undefined) tipAt(e, show(v), `${p.x} = ${fmt(xs[i])}`, el("br"), `${p.y} = ${fmt(ys[j])}`);
  });
  c.addEventListener("pointerleave", () => { $("#tip").hidden = true; });
  const bar = el("i"); bar.style.background = "linear-gradient(90deg, var(--mid), var(--complex))";
  return [c, el("div", { className: "scale" }, show(lo), bar, show(hi)), ...(live.done ? [] : [el("p", {}, "La carte s'affine…")]), ...(good.length < got.length ? [el("p", {}, "Cases vides : résultat impossible ou infini.")] : []), ...(big ? [el("p", {}, "Le rond montre tes valeurs actuelles.")] : [])];
}
function inspectMap(n) {
  const goal = el("input", { value: n.params.goal ?? "", inputMode: "decimal", placeholder: "0,9" });
  goal.dataset.key = n.id + ":goal";
  goal.onchange = () => { const v = numeric(goal.value); if (v === "" || typeof v !== "number") delete n.params.goal; else n.params.goal = v; changed({ compute: false }); inspect(); };
  const s = sweeps[n.id], plan = mapPlan(n);
  return [...mapParts(n, true), el("h2", {}, "Tracer une frontière"), el("div", { className: "ask" }, el("label", {}, "Résultat voulu ", goal)), el("p", {}, "La ligne sépare les réglages qui l'atteignent des autres."),
    ...(s?.done && plan?.key === s.key ? [el("div", { className: "actions" }, button("Télécharger la surface (CSV)", () => download([`${n.params.x},${n.params.y},resultat`, ...[...s.rows].map(([k, r]) => { const cut = k.lastIndexOf("|"); return [k.slice(cut + 1), k.slice(0, cut), r[plan.nodes[0]]?.[statOf(n)] ?? ""].join(","); })].join("\n") + "\n", n.name + ".csv", "text/csv")))] : [])];
}

const COUNT = 40, EXTRA = 24;
const sweeps = {};              // par bloc : {key, x (valeurs demandées), rows: Map("z|x" -> résultats), old (courbe précédente)}
let sweeping = false;
/** Ce dont la courbe dépend. La valeur actuelle des variables balayées n'en fait pas partie : bouger leur curseur ne recalcule rien. */
function sweepPlan(n) {
  const p = n.params, wires = wiredTo(n);
  if (!has(p.x) || !wires.length) return null;
  const a = +p.from, b = +p.to, log = !!p.log, by = has(p.by) && p.by !== p.x ? p.by : "", zs = by ? listOf(p.values) : [null];
  if (!(a < b)) return { problem: "Le début doit être plus petit que la fin." };
  if (log && a <= 0) return { problem: "Une échelle logarithmique demande un début plus grand que 0." };
  const int = whole1(p.x), at = i => { const v = log ? a * (b / a) ** (i / COUNT) : a + (b - a) * i / COUNT; return int ? Math.round(v) : +v.toPrecision(10); };
  const free = new Set([p.x, by]), print = C.causes({ ...graph, variables: graph.variables.map(v => free.has(v.name) ? { ...v, value: "·" } : v) }, root.custom);
  const nodes = [...new Set(wires.map(e => outKey(e.from, e.out)))];
  return { key: JSON.stringify([p.x, a, b, log, by, zs, int, wires.map(e => [e.out ?? 0, print[e.from]])]), at, by, zs: zs.length ? zs : [null], int, log, nodes, wires };
}
const spot = (z, x) => `${z}|${x}`;
/** Points suivants : d'abord quelques-uns répartis partout, puis entre eux, puis là où une courbe monte vite. */
function nextPoints(n, plan, s) {
  for (const step of [8, 4, 2, 1]) {
    const xs = [...new Set(Array.from({ length: COUNT / step + 1 }, (_, i) => plan.at(i * step)))];
    const left = xs.flatMap(x => plan.zs.filter(z => !s.rows.has(spot(z, x))).map(z => [z, x]));
    if (left.length) return left;
    if (s.slow && step === 2) return [];
  }
  if (plan.int || s.extra) return [];
  s.extra = true;
  const curves = seriesOf(n, plan, s), all = curves.flatMap(c => c.pts.map(q => q[1])), tall = Math.max(...all) - Math.min(...all) || 1, out = [];
  for (const c of curves) c.pts.slice(1).forEach(([x, y], i) => {
    const [w, v] = c.pts[i];
    if (Math.abs(y - v) > .07 * tall) for (const t of [1 / 3, 2 / 3]) { const m = +(plan.log ? w * (x / w) ** t : w + (x - w) * t).toPrecision(10); if (!out.some(([z, q]) => z === c.z && q === m)) out.push([c.z, m, Math.abs(y - v)]); }
  });
  return out.sort((a, b) => b[2] - a[2]).slice(0, EXTRA).map(([z, x]) => [z, x]);
}
/** Les courbes : une par fil et par valeur de la seconde variable. */
function seriesOf(n, plan, s) {
  const stat = statOf(n), out = [];
  for (const [i, e] of plan.wires.entries()) for (const z of plan.zs) {
    if (out.length >= MOST) break;
    const pts = [], id = outKey(e.from, e.out), errors = new Set();
    let exact = true;
    for (const [k, row] of s.rows) {
      const cut = k.lastIndexOf("|"), r = row[id];
      if (k.slice(0, cut) !== String(z) || !r) continue;
      if (r.error || r[stat] === null) { errors.add(r.error ?? "valeur infinie"); continue; }
      pts.push([+k.slice(cut + 1), r[stat], stat === "mean" ? r.err ?? 0 : 0]); exact &&= r.exact;
    }
    const own = node(e.from).name + (e.out ? ` ${blocks[node(e.from).type].outputs[e.out]}` : ""), tag = z === null ? "" : `${plan.by} = ${fmt(z)}`;
    out.push({ z, e, exact, error: [...errors][0] ?? "", pts: pts.sort((a, b) => a[0] - b[0]), name: !tag ? own : plan.wires.length > 1 ? `${own}, ${tag}` : tag, color: `var(--c${(plan.zs.length > 1 ? out.length : e.slot ?? i) % MOST + 1})` });
  }
  return out;
}
/** Calcule les courbes qui ne sont plus à jour, par petits paquets, sans gêner le reste. */
async function sweepAll() {
  if (sweeping) return;
  sweeping = true;
  try {
    for (let busy = true; busy;) {
      busy = false;
      for (const n of graph.nodes.filter(n => ["curve", "map"].includes(n.type))) {
        if (computing || flying) return;            // relancé à la fin du calcul principal
        const plan = n.type === "map" ? mapPlan(n) : sweepPlan(n);
        if (!plan || plan.problem) continue;
        let s = sweeps[n.id];
        if (s?.key !== plan.key) s = sweeps[n.id] = { key: plan.key, rows: new Map(), old: s?.rows.size ? (s.curves ?? s.old) : s?.old };
        if (s.done) continue;
        const todo = (n.type === "map" ? mapPoints(plan, s) : nextPoints(n, plan, s)).slice(0, 60);
        if (!todo.length) { s.done = true; drawCurve(n); continue; }
        busy = true;
        const t = performance.now();
        const { rows } = await post("/api/sweep", { graph: payload(), nodes: plan.nodes, points: todo.map(([z, x]) => ({ [n.params.x]: x, ...(plan.by ? { [plan.by]: z } : {}) })) });
        if (sweeps[n.id] !== s) continue;
        s.slow = (performance.now() - t) / rows.length > 700;
        rows.forEach((row, i) => s.rows.set(spot(...todo[i]), row));
        if ((n.type === "map" ? mapPlan : sweepPlan)(node(n.id) ?? n)?.key === s.key) drawCurve(n);
      }
    }
  } catch (e) { status(e.message, true); }
  finally { sweeping = false; }
}
function drawCurve(n) {
  if (!node(n.id)) return;
  showResult(n);
  if (selected === n.id && !$("#inspector").contains(document.activeElement)) inspect();
}
const heightAt = (pts, x, log) => {
  const i = pts.findIndex(q => q[0] >= x);
  if (i < 0 || !i && pts[0]?.[0] !== x) return null;
  if (!i) return pts[0][1];
  const u = v => log ? Math.log(v) : v, [a, b] = [pts[i - 1], pts[i]];
  return a[1] + (b[1] - a[1]) * (u(x) - u(a[0])) / (u(b[0]) - u(a[0]));
};
/** Où la courbe passe par la hauteur y : la première fois. */
const reachAt = (pts, y, log) => {
  for (let i = 1; i < pts.length; i++) {
    const [a, b] = [pts[i - 1], pts[i]];
    if (a[1] === y) return a[0];
    if ((a[1] - y) * (b[1] - y) <= 0 && a[1] !== b[1]) { const t = (y - a[1]) / (b[1] - a[1]); return log ? a[0] * (b[0] / a[0]) ** t : a[0] + t * (b[0] - a[0]); }
  }
  return null;
};
function sweepChart(n, plan, curves, big) {
  const W = big ? 348 : 336, H = big ? 270 : 210, L = 46, R = 12, T = 10, B = 36, p = n.params, log = plan.log, u = v => log ? Math.log10(v) : v, a = +p.from, b = +p.to, now = +valueOf(p.x), goal = numeric(p.goal ?? "");
  const ys = curves.flatMap(c => c.pts.flatMap(q => [q[1] - 2 * q[2], q[1] + 2 * q[2]])), chance = curves.every(c => isChance(c.e));
  let lo = chance ? 0 : Math.min(...ys), hi = chance ? 1 : Math.max(...ys);
  if (!chance) { if (lo > 0 && lo < .4 * hi) lo = 0; const pad = (hi - lo || Math.abs(hi) || 1) * .05; if (lo) lo -= pad; hi += pad; }
  const X = v => L + (u(v) - u(a)) / (u(b) - u(a)) * (W - L - R), Y = v => H - B - (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo) * (H - T - B);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart scope", role: "img", "aria-label": `Résultats selon ${p.x} : ${curves.map(c => c.name).join(", ")}` });
  for (const t of ticks(lo, hi, 4)) s.append(svg("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), class: "gridline" }), svg("text", { x: L - 6, y: Y(t) + 4, "text-anchor": "end" }, fmt(t, 3)));
  const wide = u(b) - u(a), marks = !log ? ticks(a, b, 5) : wide > 1.5 ? ticks(Math.ceil(u(a) - 1e-9), Math.floor(u(b) + 1e-9) || .1, 5).filter(Number.isInteger).map(k => 10 ** k) : [1, 2, 5].flatMap(m => [-1, 0, 1, 2].map(k => m * 10 ** (Math.floor(u(a)) + k))).filter(v => v >= a * .999 && v <= b * 1.001);
  for (const t of marks) s.append(svg("text", { x: X(t), y: H - 20, "text-anchor": "middle" }, fmt(t, 3)));
  s.append(svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, p.x + (dB(p.x) ? " (dB)" : "")), svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" }));
  const here = now >= a && now <= b;
  if (here) s.append(svg("line", { x1: X(now), x2: X(now), y1: T, y2: H - B, class: "guide" }));
  if (typeof goal === "number" && goal >= lo && goal <= hi) s.append(svg("line", { x1: L, x2: W - R, y1: Y(goal), y2: Y(goal), class: "guide" }));
  for (const c of curves) {
    const g = svg("g", { style: `--series: ${c.color}` });
    if (c.pts.some(q => q[2])) g.append(svg("path", { class: "area", style: "opacity:.18", d: path([...c.pts.map(q => [X(q[0]), Y(q[1] + 2 * q[2])]), ...c.pts.map(q => [X(q[0]), Y(q[1] - 2 * q[2])]).reverse()]) + "Z" }));
    if (c.pts.length) g.append(svg("path", { class: "line", ...(c.exact ? {} : { "stroke-dasharray": "6 3" }), d: path(c.pts.map(q => [X(q[0]), Y(q[1])])) }));
    if (plan.int && c.pts.length < 40) g.append(...c.pts.map(q => svg("circle", { cx: X(q[0]), cy: Y(q[1]), r: 2.5, class: "bead" })));
    const y = here ? heightAt(c.pts, now, log) : null;
    if (y !== null && (c.z === null || plan.zs.length === 1 || c.z === +valueOf(plan.by))) g.append(svg("circle", { cx: X(now), cy: Y(y), r: 5, class: "bead" }));
    s.append(g);
  }
  const cross = svg("line", { y1: T, y2: H - B, class: "cross", visibility: "hidden" }), tip = $("#tip"); s.append(cross);
  const from = e => { const r = s.getBoundingClientRect(); return [(e.clientX - r.x) * W / r.width, (e.clientY - r.y) * H / r.height]; };
  s.addEventListener("pointermove", e => {
    if (e.buttons) return;
    const [px] = from(e), t = Math.min(1, Math.max(0, (px - L) / (W - L - R)));
    let x = log ? a * (b / a) ** t : a + t * (b - a); if (plan.int) x = Math.round(x);
    cross.setAttribute("x1", X(x)); cross.setAttribute("x2", X(x)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(`${p.x} = ${fmt(x, 3)}`, ...curves.map(c => { const y = heightAt(c.pts, x, log); return el("div", { className: "key" }, swatch(c), el("span", {}, c.name), el("b", {}, y === null ? "—" : fmt(y, 3))); }));
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8) + "px";
  });
  s.addEventListener("pointerleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
  if (big) s.addEventListener("click", e => {
    const [, py] = from(e), y = lo + (H - B - py) / (H - T - B) * (hi - lo);
    if (y >= lo && y <= hi) { p.goal = chance ? Math.round(y * 100) / 100 : +y.toPrecision(2); changed({ compute: false }); }
  });
  return s;
}
function curveParts(n, big) {
  const plan = sweepPlan(n);
  if (!plan) return { parts: [el("p", {}, wiredTo(n).length ? "Choisis la variable à faire varier." : "Branche ici le résultat à tracer, par exemple un « Test de détection (Pfa, Pd) ».")] };
  if (plan.problem) return { parts: [el("div", { className: "error" }, plan.problem)] };
  const s = sweeps[n.id], fresh = s?.key === plan.key && s.rows.size >= 2 * plan.zs.length;
  let curves = fresh ? seriesOf(n, plan, s) : null;
  if (curves) { s.curves = curves; curves.of = n.params.x; }
  // Pendant un nouveau calcul, l'ancienne courbe reste, estompée. Elle n'a de sens que pour la même variable, et si ses fils existent encore.
  const past = s?.key === plan.key ? s.old : s?.curves, stale = !curves && past?.of === n.params.x && past.every(c => node(c.e.from));
  if (stale) { const a = +n.params.from, b = +n.params.to; curves = past.map(c => ({ ...c, pts: c.pts.filter(q => q[0] >= a && q[0] <= b) })); }
  if (!curves) return { parts: [el("p", {}, "Calcul de la courbe…")] };
  const bad = curves.filter(c => c.error), drawn = curves.filter(c => c.pts.length);
  if (!drawn.length) return { parts: [el("div", { className: "error" }, bad[0]?.error ?? "Rien à tracer.")] };
  const chart = sweepChart(n, plan, drawn, big);
  if (stale) chart.style.opacity = .45;
  const same = drawn.every(c => c.exact === drawn[0].exact), many = plan.wires.length * plan.zs.length > MOST;
  return { plan, curves: drawn, stale, parts: [chart, el("div", { className: "keys" }, ...drawn.map(c => el("div", { className: "key" }, swatch(c), el("span", {}, c.name))), ...(same ? [way(drawn[0])] : [way({ exact: true }), way({ exact: false })])),
    ...(!stale && !s.done ? [el("p", {}, "La courbe s'affine…")] : []),
    ...(bad.length ? [el("p", {}, `Des points manquent : ${bad[0].error}`)] : []), ...(many ? [el("p", {}, `Seules les ${MOST} premières courbes sont tracées.`)] : [])] };
}
function showCurve(n, box) { box.replaceChildren(...curveParts(n, false).parts); }
function inspectCurve(n) {
  const { plan, curves, stale, parts } = curveParts(n, true);
  if (!curves) return parts;
  const p = n.params, goal = el("input", { value: p.goal ?? "", inputMode: "decimal", placeholder: "0,9" });
  goal.dataset.key = n.id + ":goal";
  goal.onchange = () => { const v = numeric(goal.value); if (v === "" || typeof v !== "number") delete p.goal; else p.goal = v; changed({ compute: false }); inspect(); };
  const y = numeric(p.goal ?? ""), out = [...parts, el("h2", {}, `Trouver ${p.x}`), el("div", { className: "ask" }, el("label", {}, "Résultat voulu ", goal)), el("p", {}, "Ou touche le graphique à la hauteur voulue.")];
  if (typeof y === "number") out.push(table(["", `${p.x} pour ${fmt(y)}`], curves.map(c => { const x = reachAt(c.pts, y, plan.log); return [c.name, x === null ? "pas atteint ici" : "≈ " + fmt(x, 4)]; })));
  const now = +valueOf(p.x);
  if (now >= +p.from && now <= +p.to) out.push(el("h2", {}, `Pour ${p.x} = ${fmt(now)}`), table(["", "Résultat"], curves.map(c => { const v = heightAt(c.pts, now, plan.log); return [c.name, v === null ? "—" : fmt(v)]; })));
  if (!curves.every(c => c.exact)) out.push(el("p", {}, "Trait en tirets : points simulés. La bande autour est la marge d'erreur (deux erreurs types)."));
  if (!stale) out.push(el("div", { className: "actions" }, button("Télécharger la courbe (CSV)", () => {
    const cell = t => /[",\n]/.test(t) ? `"${t.replaceAll('"', '""')}"` : t;
    download(["courbe," + cell(p.x) + ",resultat,erreur_type", ...curves.flatMap(c => c.pts.map(q => [cell(c.name), ...q].join(",")))].join("\n") + "\n", n.name + ".csv", "text/csv");
  })));
  return out;
}

// --- variables ---------------------------------------------------------------
// « 0,5 » devient 0.5 ; tout ce qui n'est pas un nombre reste une expression.
function numeric(text) {
  const t = String(text).trim().replace(/^([+-]?\d{1,3})((?:[ \u00a0\u202f]\d{3})+)(?=$|[.,]\d+$)/, (_, a, b) => a + b.replace(/\D/g, "")).replace(",", ".");          // « 1 000 », comme dans un énoncé
  return t !== "" && Number.isFinite(+t) ? +t : units.read(t)?.value ?? t;
}
/** La valeur d'une variable telle qu'on l'écrit, et sa lecture : « 5 mV » garde son unité. */
const valueText = v => v.unit ? units.write(v.value, v.unit) : v.value;
const showValue = v => v.unit ? valueText(v) : fmt(v.value);
function setValue(v, text) {
  const x = numeric(text), got = units.read(text);
  if (typeof x !== "number") return false;
  v.value = x;
  if (got) v.unit = got.unit; else delete v.unit;
  return true;
}
/** Un résultat avec son unité : 0,005 V s'écrit 5 mV. */
const withUnit = (x, unit, digits) => { if (!unit) return fmt(x, digits); const [v, u] = units.nice(x, unit); return `${fmt(v, digits)} ${u}`; };
function newVariable() {
  const free = ["sigma", "A", "n", "k", "mu", "lambda_", ...Array.from({ length: 99 }, (_, i) => "a" + (i + 1))];
  const v = { name: free.find(f => !graph.variables.some(v => v.name === f)), value: 1 };
  graph.variables.push(v);
  return v;
}
function renderVariables() {
  const list = graph.variables;
  const add = el("button", {}, inside.length ? "Ajouter un réglage" : "Ajouter une variable");
  add.onclick = () => {
    newVariable(); changed(); $("#variables .row:last-of-type input").select();
  };
  $("#variables").replaceChildren(folding(inside.length ? "Réglages du bloc" : "Variables", ...list.map((v, i) => {
    const name = el("input", { value: v.name, "aria-label": "Nom de la variable" }), value = el("input", { value: valueText(v), inputMode: v.unit ? "text" : "decimal", title: "Tu peux écrire une unité : 5 mV", "aria-label": "Valeur de " + v.name });
    name.dataset.key = `var${i}:name`; value.dataset.key = `var${i}:value`;
    name.onchange = () => {
      const to = name.value.trim();
      if (to === v.name) return;
      if (!/^[A-Za-z]\w*$/.test(to) || list.some(o => o !== v && o.name === to)) { name.value = v.name; return status(`« ${to} » : nom déjà pris, ou autre chose que lettres, chiffres et _.`, true); }
      // Renommer suit la variable dans tous les blocs qui l'utilisent.
      const old = new RegExp(`\\b${v.name}\\b`, "g");
      for (const n of graph.nodes) for (const p of blocks[n.type].params)
        if (["int", "float", "formula"].includes(p.kind) && typeof n.params[p.name] === "string" && !(p.kind === "formula" && graph.edges.some(e => e.to === n.id && "ABCD"[e.port] === v.name))) n.params[p.name] = n.params[p.name].replace(old, to);
      for (const n of graph.nodes) if (n.type === "sliders") { n.params.vars = chosen(n).map(k => k === v.name ? to : k); if (n.params.log) n.params.log = n.params.log.map(k => k === v.name ? to : k); }
        else if (["curve", "map"].includes(n.type)) for (const k of ["x", "by", "y"]) if (n.params[k] === v.name) n.params[k] = to;
      for (const s of graph.scenarios ?? []) if (v.name in s.values) { s.values[to] = s.values[v.name]; delete s.values[v.name]; }
      for (const k of graph.search?.knobs ?? []) if (k.name === v.name) k.name = to;
      if (graph.search?.goal.text) graph.search.goal.text = graph.search.goal.text.replace(old, to);
      if (inside.length) C.renameSetting(root, inside.at(-1), v.name, to);
      v.name = to; changed();
    };
    value.oninput = () => {
      const ok = setValue(v, value.value);
      value.setAttribute("aria-invalid", !ok);
      if (ok) { changed({ redraw: false }); for (const f of layer.querySelectorAll(`[data-key$=":var:${CSS.escape(v.name)}"]`)) f.value = valueText(v); }
    };
    value.onblur = () => { value.value = valueText(v); value.removeAttribute("aria-invalid"); };
    const drop = el("button", { className: "remove", "aria-label": "Supprimer la variable " + v.name }, "×");
    drop.onclick = () => { list.splice(i, 1); changed(); };
    return el("div", { className: "row" }, name, "=", value, drop);
  }), add, paletteItem("sliders", "Curseurs", PANELS.sliders.help)));
}

// --- graphe ----------------------------------------------------------------
const defaults = b => Object.fromEntries(b.params.map(p => [p.name, structuredClone(p.default)]));
// Ajoute un bloc sous le point (x, y) de l'écran, ou au centre.
/** Descend sous les blocs déjà là. Un bloc qui n'a pas fini son calcul va encore grandir : on lui garde sa place. */
const MANY = 3, tight = () => canvas.classList.contains("compact");         // dès trois blocs, le texte laisse la place
/** Un bloc de plus : passe en blocs compacts s'il le faut, et remonte ceux du dessous pour combler le vide. */
function tighten() {
  if (tight() || graph.nodes.length + 1 < MANY) return false;
  const boxes = graph.nodes.map(n => { const e = layer.querySelector(`[data-id="${n.id}"]`); return { n, e, x: e.offsetLeft, r: e.offsetLeft + e.offsetWidth, y: e.offsetTop, h: e.offsetHeight, up: 0 }; }).sort((a, b) => a.y - b.y);
  canvas.classList.add("compact");
  boxes.forEach((b, i) => {
    b.up = Math.max(0, ...boxes.slice(0, i).filter(a => a.x < b.r && a.r > b.x && a.y + a.h <= b.y).map(a => a.up + Math.min(b.y - a.y - a.h, 60) + a.h - a.e.offsetHeight - 24));
    b.n.y -= b.up; b.e.style.top = b.n.y + "px";
  });
  return true;
}
function below(x, y, w, h) {
  for (const o of [...layer.querySelectorAll(".node")].sort((p, q) => p.offsetTop - q.offsetTop)) {
    const tall = Math.max(o.offsetHeight, tight() ? 268 : 380);
    if (o.offsetLeft < x + w && o.offsetLeft + o.offsetWidth > x && o.offsetTop < y + h && o.offsetTop + tall > y) y = o.offsetTop + tall + 24;
  }
  return [x, y];
}
let beside = null;          // le bloc à côté duquel le dernier a été posé
/** Le graphe se lit de gauche à droite : une loi va sous la précédente, ce qui reçoit un fil à droite du bloc choisi. */
function freeSpot(b) {
  const w = b.panel ? 340 : 248, h = b.panel ? 460 : tight() ? 268 : 380, k = view.k, source = n => !blocks[n.type].inputs.length;
  const all = graph.nodes, on = node(selected) ?? all.at(-1), from = b.inputs.length || !on || source(on) ? on : all.findLast(source), box = from && layer.querySelector(`[data-id="${from.id}"]`);
  beside = box ? from.id : null;
  const waiting = !box && on && layer.querySelector(`[data-id="${on.id}"]`);          // une loi pour un bloc déjà posé : à sa gauche
  if (waiting) { beside = on.id; return below(waiting.offsetLeft - w - 62, waiting.offsetTop, w, h); }
  if (!box) return below((canvas.clientWidth / 2 - view.x) / k - w / 2, Math.max((canvas.clientHeight / 2 - view.y) / k - h / 2, (24 - view.y) / k), w, h);
  if (b.inputs.length) {          // à droite de toutes les lois qui attendent un fil, même si elles tiennent sur deux colonnes
    const free = source(from) ? all.filter(n => source(n) && !graph.edges.some(e => e.from === n.id)).map(n => layer.querySelector(`[data-id="${n.id}"]`)) : [];
    return below(Math.max(...[box, ...free].map(o => o.offsetLeft + o.offsetWidth)) + 62, free.length > 1 ? Math.min(box.offsetTop, ...free.map(o => o.offsetTop)) : box.offsetTop, w, h);
  }
  // Deux ou trois lois par colonne, selon la hauteur : au-delà, une colonne de plus à gauche, qui utilise la largeur.
  const most = small.matches ? 3 : Math.max(2, Math.min(3, Math.floor((canvas.clientHeight - $("#over").offsetHeight - 60) / 205)));
  const laws = all.filter(source).map(n => layer.querySelector(`[data-id="${n.id}"]`)), column = laws.filter(o => Math.abs(o.offsetLeft - box.offsetLeft) < w);
  if (column.length % most || !tight()) return below(box.offsetLeft, box.offsetTop + 1, w, h);
  return below(Math.min(...laws.map(o => o.offsetLeft)) - w - 62, Math.min(...column.map(o => o.offsetTop)), w, h);
}
/** Montre le bloc qu'on vient de poser : avec tous les autres s'ils restent lisibles, sinon avec son voisin. */
function showNew(less) {
  if (less && !small.matches) view.k = Math.max(view.k, .95);         // les blocs ont raccourci : on peut se rapprocher
  if (small.matches) sheet("");
  const boxes = [...layer.querySelectorAll(".node")], span = (at, size) => Math.max(...boxes.map(b => b[at] + b[size])) - Math.min(...boxes.map(b => b[at]));
  const k = Math.min((canvas.clientWidth - 48) / span("offsetLeft", "offsetWidth"), (canvas.clientHeight - $("#over").offsetHeight - 80) / span("offsetTop", "offsetHeight"));
  reveal(selected, ...(k > (small.matches ? .8 : .72) ? graph.nodes.map(n => n.id) : beside ? [beside] : []));
}
function add(type, at) {
  if (C.isCustom(type) && !root.custom[type]) { type = C.bring(library[type], root.custom, matrices); register(); }
  if (!at && armed?.port.isConnected) return addBeside(type, armed);
  const b = blocks[type], r = canvas.getBoundingClientRect();
  if (!at) { const less = tighten(); insert(type, b.label, defaults(b), ...freeSpot(b)); return showNew(less); }
  insert(type, b.label, defaults(b), (at[0] - r.x - view.x) / view.k - 124, (at[1] - r.y - view.y) / view.k - 16);
  if (small.matches) { sheet(""); reveal(selected); }
}
// Groupes de la colonne de gauche : repliables, et ce choix reste dans ce navigateur.
const FOLDS = "distgraph-replis", LATER = new Set(["Toutes les lois", "Processus stochastiques", "Valeurs extrêmes", "Fiabilité et risque", "Signal et transmission"]);        // chapitres repliés au départ
let folds = {};
try { folds = JSON.parse(localStorage.getItem(FOLDS)) ?? {}; } catch { /* stockage refusé : réglage de départ */ }
const unfolded = title => folds[title] ?? !LATER.has(title);
function folding(title, ...rows) {
  const d = el("details", { open: unfolded(title) }, el("summary", {}, el("h2", {}, title)), el("div", { className: "fold" }, ...rows));
  d.dataset.group = title;
  d.ontoggle = () => { if (d.isConnected && d.open !== unfolded(title)) { folds[title] = d.open; keepFolds(); } };
  return d;
}
const groups = () => [...document.querySelectorAll("#palette details")];
function keepFolds() {
  try { localStorage.setItem(FOLDS, JSON.stringify(folds)); } catch { /* le choix ne vaut que pour cette visite */ }
  foldLabel();
}
function foldLabel() { $("#fold-all").textContent = groups().some(d => unfolded(d.dataset.group)) ? "Tout replier" : "Tout déplier"; }
$("#fold-all").onclick = () => {
  const open = !groups().some(d => d.open);
  for (const d of groups()) { folds[d.dataset.group] = open; d.open = open; }
  keepFolds();
};
// Entrée de la palette : un clic ajoute au centre, un glissement pose le bloc où on le lâche.
function paletteItem(type, label, title, made = false, inner = null) {
  const b = el("button", { className: "item", title: title + (made ? ` ${PUZZLE} : bloc fait de calculs plus simples.` : "") + " Clique, ou glisse vers le graphe." }, ...(inner ?? [label, ...(made ? [el("span", { className: "puzzle", "aria-label": "bloc composé" }, " " + PUZZLE)] : [])]));
  let dragged = false;
  b.onclick = () => { if (!dragged) add(type); };
  b.onpointerdown = e => {
    if (e.button) return;
    dragged = false;
    let ghost = null;
    const over = ev => canvas.contains(document.elementFromPoint(ev.clientX, ev.clientY));
    drag(e, ev => {
      if (!ghost && Math.hypot(ev.clientX - e.clientX, ev.clientY - e.clientY) < 6) return;
      if (!ghost) { dragged = true; $("#menu").hidden = true; ghost = el("div", { id: "ghost" }, label); document.body.append(ghost); }
      ghost.style.left = ev.clientX + "px"; ghost.style.top = ev.clientY + "px";
      ghost.classList.toggle("ok", over(ev));
    }, ev => {
      ghost?.remove();
      if (ghost && ev.type === "pointerup" && over(ev)) add(type, [ev.clientX, ev.clientY]);
    });
  };
  return b;
}
// Le bloc « Variable aléatoire » : changer de loi garde le bloc, sa place et ses fils.
function lawPicker(n) {
  const laws = Object.values(blocks).filter(b => b.law);
  const pick = el("select", {}, ...[...new Set(laws.map(b => b.law))].map(g => el("optgroup", { label: g },
    ...laws.filter(b => b.law === g).map(b => el("option", { value: b.type }, b.label)))));
  pick.value = n.type; pick.setAttribute("aria-label", "Loi de " + n.name); pick.dataset.key = n.id + ":law";
  pick.onchange = () => {
    const old = blocks[n.type].label, b = blocks[pick.value];
    if (n.name.replace(/ \d+$/, "") === old) n.name = freeName(b.label, n);     // nom jamais personnalisé
    n.type = b.type; n.params = defaults(b);
    changed();
  };
  return el("label", { className: "law" }, el("b", {}, "Loi"), pick);
}
function freeName(base, except) {
  let name = base, i = 2;
  while (graph.nodes.some(n => n !== except && n.name === name)) name = `${base} ${i++}`;
  return name;
}
/** Une flèche à côté d'un nombre : un clic change de 1, rester appuyé continue. */
function arrow(text, label, d, step) {
  const b = button(text, e => { e.preventDefault(); if (!e.detail) step(d); }, { className: "step", title: label, "aria-label": label });      // detail 0 : au clavier
  b.onpointerdown = e => {
    if (e.button) return;
    e.preventDefault(); b.setPointerCapture(e.pointerId); step(d);
    let timer = setTimeout(function again() { if (!b.isConnected) return; step(d); timer = setTimeout(again, 90); }, 450);
    b.onpointerup = b.onpointercancel = b.onlostpointercapture = () => clearTimeout(timer);
  };
  return b;
}
function insert(type, base, params, x, y, link = null) {
  const id = "n" + (1 + Math.max(0, ...graph.nodes.map(n => +n.id.slice(1) || 0)));
  const name = freeName(base);
  while (graph.nodes.some(n => Math.abs(n.x - x) < 24 && Math.abs(n.y - y) < 24)) { x += 32; y += 32; }
  graph.nodes.push({ id, type, name, x: Math.round(x), y: Math.round(y), params });
  selected = openNode = id; link?.(id); changed();      // le bloc et son fil : un seul « Annuler »
}
// Copier-coller : le bloc et ses réglages, sans ses fils.
let copied = null;
const chosenIds = () => picked?.size ? [...picked] : selected ? [selected] : [];
/** Copie les blocs choisis, avec les fils qui les relient, leurs variables et leurs blocs composés : ils se collent aussi dans un autre onglet. */
function copy(ids = chosenIds()) {
  const has = new Set(ids), nodes = graph.nodes.filter(n => has.has(n.id));
  const read = new Set(nodes.flatMap(n => Object.values(n.params).flat()).flatMap(v => typeof v === "string" ? v.match(/[A-Za-z]\w*/g) ?? [] : []));
  copied = { tab, ...structuredClone({ nodes, edges: graph.edges.filter(e => has.has(e.from) && has.has(e.to)), variables: graph.variables.filter(v => read.has(v.name)), custom: C.closure(nodes, root.custom) }) };
  const text = ids.length > 1 ? `${ids.length} blocs copiés` : `« ${copied.nodes[0].name} » copié`;
  status(text); setTimeout(() => $("#status").textContent === text && status(""), 2000);
  renderTabs();
}
function paste() {
  const { tab: from, ...rest } = copied, { nodes: all, edges, variables, custom } = structuredClone(rest);
  const nodes = inside.length ? all : all.filter(n => !["input", "output"].includes(n.type));        // une entrée n'a de sens que dans un bloc composé
  if (!nodes.length) return status("Une entrée ou une sortie se colle seulement à l'intérieur d'un bloc composé.", true);
  if (inside.some(p => p in custom)) return status("Un bloc ne peut pas se contenir lui-même.", true);
  if (from !== tab || Object.keys(custom).some(k => !root.custom[k])) { const to = C.merge({ custom }, root.custom, matrices); for (const n of nodes) n.type = to[n.type] ?? n.type; register(); }
  // Une variable du même nom garde la valeur de cet onglet ; une variable absente vient avec le bloc.
  for (const v of variables) if (!graph.variables.some(o => o.name === v.name)) graph.variables.push(v);
  if (from !== tab) {
    const mid = (k, size) => (Math.min(...nodes.map(n => n[k])) + Math.max(...nodes.map(n => n[k])) + size) / 2;
    const dx = Math.round((canvas.clientWidth / 2 - view.x) / view.k - mid("x", 248)), dy = Math.round((canvas.clientHeight / 2 - view.y) / view.k - mid("y", 300));
    for (const n of nodes) { n.x += dx; n.y += dy; }
  }
  if (nodes.length === 1) { const n = nodes[0], d = from === tab ? 32 : 0; return insert(n.type, n.name.replace(/ \d+$/, ""), n.params, n.x + d, n.y + d); }
  let next = 1 + Math.max(0, ...graph.nodes.map(n => +n.id.slice(1) || 0));
  const ids = {}, shift = () => { for (const n of nodes) { n.x += 32; n.y += 32; } };
  if (from === tab) shift();
  while (nodes.some(n => graph.nodes.some(m => Math.abs(m.x - n.x) < 24 && Math.abs(m.y - n.y) < 24))) shift();
  for (const n of nodes) { n.id = ids[n.id] = "n" + next++; n.name = freeName(n.name.replace(/ \d+$/, "")); graph.nodes.push(n); }
  for (const e of edges) if (ids[e.from] && ids[e.to]) graph.edges.push({ ...e, from: ids[e.from], to: ids[e.to] });
  selected = nodes.at(-1).id; pick(Object.values(ids)); changed();
}
/** Supprime plusieurs blocs d'un coup : un seul « Annuler » les rend tous. */
function removeAll(ids) {
  const gone = new Set(ids);
  graph.nodes = graph.nodes.filter(n => !gone.has(n.id));
  graph.edges = graph.edges.filter(e => !gone.has(e.from) && !gone.has(e.to));
  if (gone.has(selected)) selected = null;
  pick(null); changed(); inspect();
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
function connect(from, to, port, out = 0) {
  if (reaches(to, from)) {
    status("Impossible : cela créerait une boucle.", true);
    return setTimeout(() => $("#status").textContent.startsWith("Impossible") && status(""), 4000);
  }
  if (["scope", "curve", "map"].includes(node(to).type)) {
    const mine = graph.edges.filter(e => e.to === to);
    if (mine.some(e => e.from === from && (e.out ?? 0) === out)) return;
    if (mine.length >= MOST) return status(`Au plus ${MOST} fils ici : ajoute un autre bloc.`, true);
    // Chaque fil garde sa couleur, même si on en retire un autre.
    const slot = Array.from({ length: MOST }, (_, i) => i).find(i => !mine.some(e => e.slot === i));
    graph.edges.push({ from, ...(out ? { out } : {}), to, port, slot });
    return changed();
  }
  if (!blocks[node(to).type].variadic) graph.edges = graph.edges.filter(e => e.to !== to || e.port !== port);
  graph.edges.push({ from, ...(out ? { out } : {}), to, port });
  changed();
}
// Affichage concis : chaque bloc montre son nom et son résultat ; celui qu'on touche s'ouvre en entier.
const CONCISE = "distgraph-concis";
let concise = small.matches, openNode = null;          // allumé d'office sur téléphone, sauf choix contraire
try { concise = (localStorage.getItem(CONCISE) ?? (concise ? "1" : "0")) === "1"; } catch { /* stockage refusé */ }
// Ce que montre un bloc, au choix de chacun, dans l'ordre du bloc : [classe, nom, explication, d'office en concis, d'office en entier].
// `null` en entier : toujours là, donc pas proposé.
const SECTIONS = [["ports", "Toutes les entrées et sorties", "« A, réel continu », « Y, réel discret »", true, null], ["kind", "Nom de base", "« Somme », « Uniforme »…", true, null],
  ["chart", "Courbe", "", false, true], ["value", "Probabilité ou valeur", "quand le résultat est un nombre", true, true], ["formula", "Formule", "la loi ou la densité", true, true],
  ["mean", "Moyenne", "", false, true], ["std", "Médiane et écart-type", "", false, false], ["var", "Variance", "", false, false], ["quantiles", "Quantiles", "5, 25, 75 et 95 %", false, false]];
const KEPT_IN = { concise: "distgraph-concis-sections", full: "distgraph-sections" };
const offered = mode => SECTIONS.filter(p => mode === "concise" || p[4] !== null), usual = mode => offered(mode).filter(p => p[mode === "concise" ? 3 : 4]).map(p => p[0]);
const contents = Object.fromEntries(Object.entries(KEPT_IN).map(([mode, key]) => {
  let kept = null;
  try { kept = JSON.parse(localStorage.getItem(key)); } catch { /* stockage refusé ou abîmé */ }
  return [mode, new Set(Array.isArray(kept) ? kept : usual(mode))];
}));
const modeNow = () => concise ? "concise" : "full", isConcise = n => concise && openNode !== n.id;
/** Les sections à montrer sur ce bloc. */
const sectionsOf = n => contents[isConcise(n) ? "concise" : "full"];
function setParts(next) {
  const mode = modeNow();
  contents[mode] = new Set(next);
  try { localStorage.setItem(KEPT_IN[mode], JSON.stringify([...next])); } catch { /* idem */ }
  render(); spread();
}
/** Des blocs devenus plus hauts descendent ceux qu'ils recouvrent. */
function spread() {
  const boxes = graph.nodes.map(n => ({ n, e: layer.querySelector(`[data-id="${n.id}"]`) })).sort((a, b) => a.n.y - b.n.y);
  let moved = false;
  boxes.forEach(({ n, e }, i) => {
    for (const a of boxes.slice(0, i)) if (a.n.x < n.x + e.offsetWidth && a.n.x + a.e.offsetWidth > n.x && a.n.y + a.e.offsetHeight + 16 > n.y) { n.y = Math.round(a.n.y + a.e.offsetHeight + 24); moved = true; }
  });
  if (moved) { changed({ compute: false }); fit(); status("Les blocs se sont écartés pour faire de la place. « Annuler » les remet."); }
}
/** Le choix du contenu, posé près du bouton qui l'ouvre. */
function chooseParts(by) {
  const panel = $("#parts");
  if (!panel.hidden) { panel.hidden = true; return; }
  const draw = () => panel.replaceChildren(el("b", {}, concise ? "Sur un bloc concis" : "Sur un bloc entier"), ...offered(modeNow()).map(([k, label, tell]) => {
    const input = el("input", { type: "checkbox", checked: contents[modeNow()].has(k) });
    input.onchange = () => { const now = contents[modeNow()]; setParts(input.checked ? [...now, k] : [...now].filter(p => p !== k)); };
    return el("label", {}, input, el("span", {}, label, ...(tell ? [el("small", {}, tell)] : [])));
  }), el("div", { className: "end" }, button("Par défaut", () => { setParts(usual(modeNow())); draw(); }), button("Fermer", () => { panel.hidden = true; by.focus(); })));
  draw(); panel.hidden = false;
  const r = by.getBoundingClientRect(), up = r.top > innerHeight / 2;
  panel.style.left = Math.max(8, Math.min(r.right - panel.offsetWidth, innerWidth - panel.offsetWidth - 8)) + "px";
  panel.style.top = Math.max(8, up ? r.top - panel.offsetHeight - 10 : r.bottom + 6) + "px";
}
/** Coupe une formule là où on peut aller à la ligne : avant le domaine, puis avant =, + et − hors de toute parenthèse. */
function breaks(tex, all) {
  const out = [""]; let depth = 0;
  for (const t of tex.match(/,\\;|\\[A-Za-z]+|\\.|[^]/g) ?? []) {
    if (t === "{" || t === "(" || t === "[") depth++;
    else if (t === "}" || t === ")" || t === "]") depth--;
    if (t === ",\\;" && depth === 0) { out.push(""); continue; }
    if (all && depth === 0 && /^[=+-]$/.test(t) && !/(^|=|\\sim)\s*$/.test(out.at(-1)) && !(t === "=" && out.length === 1 && out[0].length < 22)) out.push("");          // « f(x) » ne reste pas seul sur sa ligne
    out[out.length - 1] += t;
  }
  return out.map(t => t.trim()).filter(Boolean);
}
/** La largeur qu'un bloc peut prendre sans toucher son voisin de droite. */
function roomFor(n) {
  const high = o => layer.querySelector(`[data-id="${o.id}"]`)?.offsetHeight || 200;
  const near = graph.nodes.filter(o => o.id !== n.id && o.x > n.x && o.y < n.y + 200 && o.y + high(o) > n.y).map(o => o.x - n.x - 44);
  return Math.max(248, Math.min(400, ...near));
}
/** Les formules d'un bloc concis, en entier : sur la ligne du résultat, sinon dessous, coupées, puis rétrécies. */
function conciseFormula(n, box, texts) {
  const card = box.closest(".node"), line = el("div", { className: "formula", title: "Formule exacte ; détail dans le panneau de droite" });
  box.append(line);
  const put = list => line.replaceChildren(...list.map(t => el("span", {}, t.startsWith("…") ? t : math(t, false)))), need = () => Math.max(...[...line.children].map(s => s.offsetWidth)), fits = () => need() <= line.clientWidth;
  put(texts);
  if (fits() && texts.length === 1) return;
  line.classList.add("wide");
  if (!fits()) put(texts.flatMap(t => t.startsWith("…") ? [t] : breaks(t)));
  if (!fits()) {
    card.style.width = Math.min(roomFor(n), Math.max(248, need() + 26)) + "px";
    if (!fits()) {
      // Morceau par morceau, tant que la ligne n'est pas pleine.
      const whole = [...line.children].map(s => s.offsetWidth <= line.clientWidth), now = texts.flatMap(t => t.startsWith("…") ? [t] : breaks(t));
      const list = now.flatMap((t, k) => {
        if (whole[k] || t.startsWith("…")) return [t];
        const rows = [];
        for (const piece of breaks(t, true)) {
          const longer = rows.length ? rows.at(-1) + " " + piece : piece;
          put([longer]);
          if (rows.length && !fits()) rows.push(piece); else rows[Math.max(0, rows.length - 1)] = longer;
        }
        return rows;
      });
      put(list);
    }
  }
  for (const s of line.children) {
    const k = line.clientWidth / s.offsetWidth;
    if (k < 1) { const h = s.offsetHeight; s.style.transform = `scale(${k})`; s.style.height = h * k + "px"; }
  }
}
function unfold(id) {
  openNode = id;
  layer.querySelectorAll(".node").forEach(e => {
    const was = e.classList.contains("open"), on = e.dataset.id === id;
    e.classList.toggle("open", on);
    if (was !== on && node(e.dataset.id)) showResult(node(e.dataset.id));          // la formule se remet à la bonne taille
  });
  drawWires();
}
function setConcise(on) {
  concise = on; openNode = null;
  try { localStorage.setItem(CONCISE, on ? "1" : "0"); } catch { /* idem */ }
  render(); fit();
}
function select(id) {
  selected = id;
  if (concise && openNode && openNode !== id) unfold(null);
  document.querySelectorAll(".node").forEach(e => e.classList.toggle("selected", e.dataset.id === id));
  inspect(); drawWires();
}

function render() {
  const active = document.activeElement?.dataset?.key;
  layer.replaceChildren(...graph.nodes.map(renderNode));
  canvas.classList.toggle("compact", graph.nodes.length >= MANY); canvas.classList.toggle("concise", concise);
  for (const [k] of SECTIONS) canvas.classList.toggle("see-" + k, contents.concise.has(k));
  for (const id of ["concise", "show-concise"]) $("#" + id).setAttribute("aria-pressed", concise);
  graph.nodes.forEach(showResult); showBusy();
  renderVariables(); renderMine(); drawWires(); inspect();
  if (picked) showPicked();
  if (active) document.querySelector(`[data-key="${CSS.escape(active)}"]`)?.focus();
}
// Réglages qui ne servent que pour certains choix.
const WHEN = { bootstrap: { other: p => p.what === "corr" }, compare: { high: p => p.op === "in" || p.op === "out" }, conditional: { high: p => p.op === "in" || p.op === "out" }, logic: { k: p => p.op === "atleast" }, system: { k: p => p.kind === "k" }, path: { keep: p => p.kind === "memory" }, learned: { sigma: p => p.about === "mean" } };
const WIDE = new Set(["kind", "about", "give", "rule", "model", "way", "target", "scheme", "what", "side"]);
/** Les colonnes du tableau branché sur ce bloc, ou null. */
function columnsWired(n) {
  const e = graph.edges.find(e => e.to === n.id), from = e && node(e.from);
  return from?.type === "dataset" ? columnsOf(from.params.data ?? blocks.dataset.params[0].default) : null;
}
/** Un fichier choisi devient le contenu du bloc « Tableau de données ». */
async function loadTable(n, f) {
  try {
    if (f.size > 5e6) throw new Error("Fichier trop gros : au plus 5 Mo et 5 000 lignes.");
    let text;
    if (/\.xls[xm]$/i.test(f.name)) {
      const u = new Uint8Array(await f.arrayBuffer()); let t = "";
      for (let k = 0; k < u.length; k += 32768) t += String.fromCharCode(...u.subarray(k, k + 32768));
      text = (await post("/api/table", { data: btoa(t) })).text;
    } else text = await f.text();
    if (!text?.trim()) throw new Error("Ce fichier ne contient pas de tableau lisible.");
    n.params.data = text.trim();
    // Un bloc branché oublie les colonnes que ce fichier n'a pas.
    const names = columnsOf(n.params.data).map(c => c.name.toLowerCase()), lost = t => String(t ?? "").split(/[;\n]/).some(c => c.trim() && !names.includes(c.trim().toLowerCase()));
    for (const e of graph.edges) {
      const p = e.from === n.id && blocks[node(e.to).type].inputs[0]?.accepts === "données" && node(e.to).params;
      if (p && ["target", "using", "column", "other"].some(k => lost(p[k]))) for (const k of ["target", "using", "at", "wanted", "column", "other"]) if (k in p) p[k] = "";
    }
    if (n.name === blocks.dataset.label) n.name = f.name.replace(/\.\w+$/, "");
    changed();
  } catch (e) { status(e.message, true); }
}
/** Le titre sert à déplacer le bloc ; il ne devient un champ que le temps de le renommer. */
function rename(name) { if (picked) return; name.readOnly = false; name.focus(); name.select(); }
function renderNode(n) {
  const b = blocks[n.type];
  const name = el("input", { className: "name", value: n.name, title: "Tire pour déplacer ; double-clic pour renommer", "aria-label": "Nom du bloc", readOnly: true });
  name.dataset.key = n.id + ":name";
  name.onchange = () => { n.name = name.value.trim() || b.label; name.value = n.name; showKind(); changed({ redraw: false }); };
  name.ondblclick = () => rename(name);
  name.onblur = () => { name.readOnly = true; };
  name.onkeydown = e => {
    if (name.readOnly ? e.key === "Enter" || e.key === "F2" : false) { e.preventDefault(); rename(name); }
    else if (!name.readOnly && e.key === "Enter") name.blur();
    else if (!name.readOnly && e.key === "Escape") { e.stopPropagation(); name.value = n.name; name.blur(); }
  };
  const close = el("button", { className: "remove", title: "Supprimer (touche Suppr, ou clic molette sur le bloc)", "aria-label": "Supprimer " + n.name }, "×");
  close.onclick = () => remove(n.id);
  const how = helpFor(n.type).length ? [button("?", () => showExample(n.type), { className: "howto", title: "Voir un exemple qui utilise ce bloc", "aria-label": `Voir un exemple avec « ${b.label} »` })] : [];
  const box = el("div", { className: "node" + (n.id === selected ? " selected" : "") + (n.id === openNode ? " open" : "") + (["scope", "curve", "profile", "map"].includes(n.type) ? " scope-node" : "") },
    el("div", { className: "head" }, name, ...how, ...(isMade(b) ? [button(PUZZLE, () => showMade(n), { className: "made", title: "Pas une brique de base : voir comment il est fait", "aria-label": `Voir comment « ${b.label} » est fait` })] : []), close), el("div", { className: "kind" }, ...(b.law ? [lawPicker(n)] : [el("b", {}, b.label)]), el("span", { className: "tell" }, b.help)));
  // En mode concis, le bloc garde son nom de base sous celui qu'on lui a donné (« Somme 2 » le dit déjà).
  const base = el("span", { className: "law-name" }), showKind = () => { base.textContent = n.name.replace(/ \d+$/, "") !== b.label ? b.label : ""; };
  box.querySelector(".head").after(el("div", { className: "sub" }, base));
  box.style.setProperty("--rows", Math.max(b.inputs.length, (b.outputs ?? [b.output]).length));
  if (b.law) box.classList.add("law-node");
  showKind();
  box.dataset.id = n.id; box.querySelector(".kind").title = b.help;
  box.onmousedown = e => { if (e.button === 1) e.preventDefault(); };        // sinon le navigateur se met à défiler
  box.onauxclick = e => { if (e.button === 1) { e.preventDefault(); remove(n.id); } };
  box.style.left = n.x + "px"; box.style.top = n.y + "px";
  const ins = el("div");
  b.inputs.forEach(({ name: label }, port) => {
    const p = el("button", { className: "port in", "aria-label": `Entrée ${label} de ${n.name}` });
    p.dataset.port = port;
    ins.append(el("div", { className: "port-row" }, p, label, el("small")));
  });
  const outs = el("div", {}, ...(b.outputs ?? [b.output]).map((label, k) => {
    const p = el("button", { className: "port out", "aria-label": b.outputs ? `Sortie ${label} de ${n.name}` : "Sortie de " + n.name });
    p.dataset.out = k;
    return el("div", { className: "port-row right" }, p, label, el("small"));
  }));
  if (b.inputs.length || !b.panel) box.append(el("div", { className: "ports" }, ins, outs));
  if (n.type === "sliders") box.append(...sliderRows(n));
  if (n.type === "curve") box.append(...curveRows(n));
  if (n.type === "map") box.append(...mapRows(n));
  for (const p of b.params) {
    if (p.name === "k" && (n.type === "repeat" || n.type === "reduce") && !/^(kth|sum_)/.test(n.params.agg)) continue;
    if (n.type === "reduce" && p.name === "i" && n.params.agg !== "element") continue;
    if (WHEN[n.type]?.[p.name]?.(n.params) === false) continue;
    if (p.name === "m" && n.type === "modulus" && n.params.phase !== "psk") continue;
    if (n.type === "vector" && (p.name === "cov" ? n.params.corr === "iid" : ["n", "var"].includes(p.name) && n.params.corr !== "iid")) continue;
    const port = Object.keys(b.fallback).find(k => b.fallback[k] === p.name);
    if (port && graph.edges.some(e => e.to === n.id && e.port === +port)) continue;       // le fil remplace la valeur
    const v = n.params[p.name] ?? p.default;
    if (b.inputs[0]?.accepts === "données") {
      const row = columnFields({ el, n, p, cols: columnsWired(n), fmt, set: (next, redraw = true) => { Object.assign(n.params, next); changed({ redraw }); } });
      if (row !== null) { if (row) box.append(row); continue; }
    }
    let input;
    if (p.kind === "drawing") {
      box.append(pad({ el, svg, path, fmt }, () => n.params[p.name] ?? p.default, t => { n.params[p.name] = t; }, () => changed({ redraw: false }), numeric));
      continue;
    }
    if (p.kind === "matrix") {
      const open = el("button", {}, v.rows ? `${v.rows.length} × ${v.rows.length}, modifier` : `${v.name} (${v.size} × ${v.size})`);
      open.onclick = () => editMatrix(n);
      box.append(el("div", { className: "param wide" }, el("span", {}, p.label), open));
      continue;
    }
    if (p.kind === "choice") {
      input = el("select", {}, ...p.choices.map(([k, l]) => el("option", { value: k }, l)));
      input.value = v;
    } else if (p.kind === "lines") {
      input = el("textarea", { value: v, rows: Math.min(7, Math.max(2, String(v).split("\n").length)), spellcheck: false });
      input.onpointerdown = e => e.stopPropagation();
    } else input = el("input", { value: v, ...(p.kind === "formula" ? { spellcheck: false, autocapitalize: "off", title: "Lettres des fils, tes variables, + − * / ^, sqrt, exp, ln, log10, abs, sin, cos, min, max, si(A > 3; B; 0)" } : p.kind === "text" ? {} : { title: (p.label === "dim" ? "Plus de 1 : un vecteur de tirages indépendants, tous de cette loi. " : "") + "Un nombre, ou une expression avec tes variables : 2*sigma^2" }) });
    input.dataset.key = n.id + ":" + p.name;
    const update = redraw => {
      n.params[p.name] = ["text", "choice", "lines", "formula"].includes(p.kind) ? input.value : units.read(input.value) ? input.value.trim() : numeric(input.value);
      changed({ redraw });
    };
    if (p.kind === "choice") input.onchange = () => update(true); else input.oninput = () => update(false);
    const step = d => {
      const v = numeric(input.value);
      if (typeof v === "number") { input.value = Math.min(p.max ?? Infinity, Math.max(p.min ?? -Infinity, v + d)); update(false); }
    };
    if (p.kind === "int") input.onkeydown = e => { const d = { ArrowUp: 1, ArrowDown: -1 }[e.key]; if (d && typeof numeric(input.value) === "number") { e.preventDefault(); step(d); } };
    if (p.label === "dim") {        // juste sous la loi, dans l'en-tête
      box.querySelector(".law").after(el("label", { className: "law" }, el("b", {}, "dim"), input, arrow("▼", "Diminuer la dimension", -1, step), arrow("▲", "Augmenter la dimension", 1, step)));
      if (p.name === "dim" && String(v) === "1") {         // une seule valeur, le cas courant : le réglage attend qu'on le demande
        const row = input.parentNode, ask = button("vecteur", e => { e.preventDefault(); row.hidden = false; ask.remove(); step(1); }, { className: "many", title: "Plusieurs tirages indépendants de cette loi, dans un seul fil" });
        row.hidden = true; box.querySelector(".law").append(ask);
      }
      continue;
    }
    const row = el("label", { className: "param" + (["text", "lines", "formula"].includes(p.kind) || WIDE.has(p.name) && p.kind === "choice" && b.late || p.name === "agg" || n.type === "apply" || n.type === "logic" && p.name === "op" || ["scope", "profile"].includes(n.type) ? " wide" : "") }, el("span", {}, p.label), input);
    if (port) row.dataset.fill = port;
    if (n.type === "dataset") {
      input.rows = 6; input.onchange = () => update(true);          // les blocs branchés proposent les nouvelles colonnes
      const file = el("input", { type: "file", accept: ".csv,.txt,.tsv,.xlsx,.xlsm,text/csv,text/plain" });
      file.onchange = () => file.files[0] && loadTable(n, file.files[0]);
      const pickFile = el("label", { className: "file" }, "Importer un fichier (CSV, Excel)", file);
      pickFile.onpointerdown = e => e.stopPropagation();
      box.append(row, el("div", { className: "param wide" }, pickFile));
      continue;
    }
    if (p.name === "data" && ["learned", "check"].includes(n.type)) {          // « 41,5,66,2 » : deux nombres ou quatre ? On montre ce qui a été lu
      const read = el("small", { className: "read" }), tell = () => { const k = countOf(input.value); read.textContent = k > 1 ? `${k} nombres lus` : k ? "1 nombre lu" : "aucun nombre"; };
      tell(); input.addEventListener("input", tell); row.append(read);
    }
    if (n.type === "likelihood" && p.name === "im" || ["qq", "joint", "profile"].includes(n.type) && p.name === "part") row.dataset.plane = "";      // seulement entre complexes, voir showResult
    if (n.type === "profile" && p.name === "element") row.dataset.many = "";
    if (n.type === "convert" && p.name === "bits") row.dataset.bits = "";
    box.append(row);
  }
  const ring = svg("svg", { class: "ring", "aria-hidden": "true" });
  ring.append(svg("rect"));
  if (n.type !== "sliders") box.append(el("div", { className: "result" }), ring);
  return box;
}
const R = reports({ el, svg, fmt, pct, prob: p => prob(p), table, ticks, path: p => path(p), tipAt, swatch, hideTip: () => { $("#tip").hidden = true; } });
/** Étiquette d'un résultat : calculé par des formules, ou estimé par des tirages au hasard. */
const WAYS = {
  "by-formula": ["Analytique", "Calculé à partir des formules, sans tirage au hasard"],
  "by-cells": ["Calcul numérique", "Sans tirage au hasard, mais sans formule courte : les probabilités sont additionnées case par case, à environ 0,002 près"],
  "by-draws": ["Monte Carlo", "Estimé par des tirages au hasard : le résultat est approché"],
};
const wayOf = r => r.raw ? "" : !r.exact ? "by-draws" : r.numeric ? "by-cells" : "by-formula";
const way = r => r.raw ? "" : el("span", { className: "way " + wayOf(r), title: WAYS[wayOf(r)][1] }, WAYS[wayOf(r)][0]);
const S = studies({ units, showValue, el, svg, button: (...x) => button(...x), table, fmt, pct, numeric, R, post, payload, node, changed, math, download, solutionChart, inspect: () => inspect(), keyOf, graph: () => graph, blocks: () => blocks, results: () => results, snapshot: () => snapshot, whole: () => whole(root),
  isChance: n => isChance({ from: n.id }), versusLabel: v => VERSUS[v.kind].label(v), unused: (n, p) => WHEN[n.type]?.[p.name]?.(n.params) === false || Object.entries(blocks[n.type].fallback).some(([port, name]) => name === p.name && graph.edges.some(e => e.to === n.id && e.port === +port)) });
const offTarget = d => Math.abs(d.pfa - d.target) > .05 * d.target;
/** Une ligne de bloc : le nom, la formule avec les variables si on l'a, puis la valeur. */
function factLine(label, tex, value, className = "") {
  return el("div", { className: "fact " + className, title: tex ? label + " : avec tes variables, puis sa valeur actuelle" : "" },
    el("span", {}, label + " ", ...(tex ? ["= ", el("span", { className: "letters" }, math(tex, false)), " "] : []), el("span", { className: "now" }, tex ? "≈ " : "", el("b", {}, value))));
}
/** Une unité au carré, pour la variance. */
const squared = unit => !unit ? "" : " " + (/^[^\s/·*^]+$/.test(unit) ? unit : `(${unit})`) + "²";
const lasting = r => r.no_mean || r.std === null || r.std === undefined ? undefined : r.std;
/** Médiane, écart-type, variance, quantiles : les lignes de chaque section, vides s'ils n'existent pas. */
function spreadOf(r) {
  const middle = r.complex ? undefined : r.quantiles?.find(([p]) => p === .5)?.[1], wide = lasting(r), own = r.spread ?? {};
  return {
    std: [...(middle === undefined ? [] : [factLine("Médiane", own.median?.tex, withUnit(middle, r.unit))]),
      ...(wide === undefined ? [] : [factLine("Écart-type", own.std?.tex, r.complex || !r.unit ? fmt(sure(wide, r.std_error)) : withUnit(sure(wide, r.std_error), r.unit))])],
    var: wide === undefined ? [] : [factLine("Variance", own.var?.tex, fmt(sure(wide ** 2, r.std_error && 2 * wide * r.std_error)) + squared(r.unit))],
    quantiles: r.complex ? [] : (r.quantiles ?? []).flatMap(([p, v], i) => p === .5 ? [] : [factLine(Math.round(p * 100) + " %", own.quantiles?.[i]?.tex, withUnit(sure(v, r.quantile_errors?.[i]), r.unit))]),
  };
}
/** Une formule trop large rétrécit ; au-delà, elle se lit dans le panneau et le nombre suffit ici. */
function fitLetters(box) {
  for (const f of box.querySelectorAll(".fact .letters")) {
    const room = f.closest(".fact").clientWidth - 4, need = f.getBoundingClientRect().width / view.k, k = room / need;
    if (!need || k >= 1) continue;
    if (k >= .6) { f.style.fontSize = k * 100 + "%"; continue; }
    const now = f.parentElement.querySelector(".now");
    f.previousSibling.remove(); f.remove(); now.firstChild.replaceWith("");
  }
}
function showResult(n) {
  const box = layer.querySelector(`[data-id="${n.id}"] .result`), r = results[keyOf(n.id)];
  if (!box) return;
  box.classList.remove("stale");
  const card = box.closest(".node"), known = r && !r.error;
  card.classList.toggle("letters-soon", waitingLetters && !!r);
  card.style.width = "";          // élargi seulement pour une longue formule, en mode concis
  for (const k in WAYS) card.classList.toggle(k, !!known && wayOf(r) === k);
  showPorts(n);
  for (const row of card.querySelectorAll("[data-plane]")) row.hidden = !graph.edges.some(e => e.to === n.id && source(e)?.complex);
  for (const row of card.querySelectorAll("[data-many]")) row.hidden = !graph.edges.some(e => e.to === n.id && source(e)?.vector);
  for (const row of card.querySelectorAll("[data-bits]")) row.hidden = n.params.mode === "clip";
  if (n.type === "profile") return showProfile(n, box);
  if (n.type === "scope") return showScope(n, box);
  if (n.type === "curve") return showCurve(n, box);
  if (n.type === "map") return box.replaceChildren(...mapParts(n));
  if (!r) return box.replaceChildren();
  if (r.error) return box.replaceChildren(el("div", { className: "error" }, r.error));
  const twice = blocks[n.type].variadic && graph.edges.filter(e => e.to === n.id).find((e, i, all) => all.findIndex(f => f.from === e.from && (f.out ?? 0) === (e.out ?? 0)) < i);
  if (twice) setTimeout(() => box.isConnected && box.append(el("div", { className: "twice" }, `« ${node(twice.from)?.name} » est branché deux fois : ${n.type === "linked" ? "ici, deux tirages liés de la même loi" : "c'est le même tirage, pas un deuxième"}.`)));
  if (["max", "min"].includes(n.type) && graph.edges.filter(e => e.to === n.id).length === 1)
    setTimeout(() => box.isConnected && box.append(el("div", { className: "twice" }, `Une seule entrée : le résultat est cette entrée, sans changement. Branche une autre loi, ou prends « ${blocks.repeat.label} » pour garder le plus ${n.type === "max" ? "grand" : "petit"} de n tirages.`)));
  // Un avertissement du panneau se voit aussi sur le bloc : au téléphone, le panneau est souvent fermé.
  if (r.versus?.mixed || r.detection && r.detection.pd < r.detection.pfa * .9 || r.report?.some?.(p => p.text?.startsWith("Attention")))
    setTimeout(() => box.isConnected && box.append(el("div", { className: "twice warn" }, "⚠ Attention : lis l'explication dans Résultat.")));
  if (r.unrelated) setTimeout(() => box.isConnected && box.append(el("div", { className: "twice warn" }, `⚠ ${UNRELATED}`)));
  const want = sectionsOf(n), short = isConcise(n), section = (key, ...inside) => want.has(key) && inside.some(Boolean) ? [el("div", { className: "section sec-" + key }, ...inside.filter(Boolean))] : [];
  const number = (label, value) => el("div", { className: "mean" }, el("span", {}, label + " ", el("b", {}, value)), ...(short ? [] : [way(r)]));
  if (r.versus) return box.replaceChildren(...section("chart", versusChart(n, r.versus, true) ?? ""), ...section("value", number(VERSUS[r.versus.kind].label(r.versus), versusValue(r))));
  const head = r.report && R.headline(r.report);
  if (r.metric !== undefined && head) return box.replaceChildren(...section("chart", R.mini(r.report) ?? ""), ...section("value", number(...head)));
  const event = isEvent(n), plain = r.vector || r.detection || event || r.nature === "point", badge = short ? [] : [way(r)];
  const letters = r.expected?.tex && !r.vector && !r.detection && /[a-zA-Z]/.test(r.expected.tex) ? r.expected.tex : null;
  const value = !plain ? [] : letters ? [factLine(event ? "P" : blocks[n.type].output, letters, event ? chance(r.expected.value) : mean({ ...r, mean: r.expected.value }), "mean")]
    : [el("div", { className: "mean" }, r.vector ? el("span", {}, "dim = ", el("b", {}, r.dim)) : r.detection ? el("span", { title: "Probabilité de détection" }, "Pd ", el("b", {}, prob(r.detection.pd)), ...(offTarget(r.detection) ? [el("short", { className: "real-pfa", title: "Le seuil ne peut pas atteindre exactement la fausse alarme demandée" }, `Pfa réelle ${prob(r.detection.pfa)}, demandée ${prob(r.detection.target)}`)] : []))
      : event ? el("span", { title: "Probabilité que ce soit vrai" }, bound(r) ? "P " : "P = ", el("b", {}, eventChance(r))) : el("span", {}, blocks[n.type].output + " = ", el("b", {}, mean(r))))];
  const average = plain ? [] : r.no_mean ? [el("div", { className: "fact", title: "Des valeurs immenses reviennent trop souvent" }, el("span", {}, "Pas de moyenne"))]
    : [factLine("Moyenne 𝔼", letters, mean(letters ? { ...r, mean: r.expected.value } : r))];
  (value[0] ?? average[0])?.append(...badge);
  const top = head ? [el("div", { className: "mean" }, el("span", {}, head[0] + " ", el("b", {}, head[1])))] : [], lines = plain ? { std: [], var: [], quantiles: [] } : spreadOf(r);
  const all = r.literal?.lines ?? (r.formula.length ? r.formula : r.marginal ?? []), lucky = short && !r.exact && !r.raw && !r.early && !r.marginal?.length && !event;
  const pieces = n.type === "constant" ? [] : short ? (all[0]?.startsWith("\\text{densité exacte") ? all.filter(t => /^f(_Y)?\(/.test(t)) : all.slice(0, 1)) : all.slice(0, 1);
  box.replaceChildren(...section("chart", r.detection ? rocChart(r.detection, true) : sparkline(r.plot)), ...section("value", ...top, ...(short && head ? [] : value)),
    ...section("formula", pieces.length ? el("i", { hidden: true }) : null, lucky ? el("div", { className: "by-luck" }, "Loi simulée") : null),
    ...section("mean", ...average), ...section("std", ...lines.std), ...section("var", ...lines.var), ...section("quantiles", ...lines.quantiles),
    ...(r.given > 0 && !short ? [el("div", { className: "section" }, el("div", { className: "true-in" }, "Condition vraie : ", el("b", {}, pct(r.given)), " des cas"))] : []));
  fitLetters(box);
  const place = box.querySelector(".sec-formula");
  if (!place || !pieces.length) return;
  place.firstChild.remove();
  if (short) {
    // Autant de morceaux qu'il en tient au-dessus du bloc suivant.
    const below = Math.min(...graph.nodes.filter(o => o.y > n.y && Math.abs(o.x - n.x) < 248).map(o => o.y - n.y - 12));
    for (let k = Math.min(3, pieces.length); k; k--) {
      const rest = pieces.length - k;
      place.querySelector(".formula")?.remove(); card.style.width = "";
      conciseFormula(n, place, [...pieces.slice(0, k), ...(rest ? [`… ${rest} autre${rest > 1 ? "s" : ""} morceau${rest > 1 ? "x" : ""} dans Résultat`] : [])]);
      if (card.offsetHeight <= below) break;
    }
    return;
  }
  const f = el("span", {}, math(pieces[0], false), r.formula.length && !r.iid ? "" : " (chaque élément)"), line = el("div", { className: "formula", title: "Formule exacte ; détail dans le panneau de droite" }, f);
  place.append(line);
  const k = line.clientWidth / f.offsetWidth;
  if (k < 1) f.style.transform = `scale(${Math.max(k, .6)})`;
}
// Étiquette chaque port avec son type : celui qui passe dans le fil, ou celui attendu.
function showPorts(n) {
  const box = layer.querySelector(`[data-id="${n.id}"]`), b = blocks[n.type];
  const paint = (port, res, wired, text, all = [res]) => {
    const type = typeOf(res), shapes = new Set(all.map(r => r?.nature === "point" ? "discrete" : r?.nature));
    // La forme dit la nature : carré, discret ; rond, continu ; moitié-moitié, les deux.
    port.className = port.className.replace(/ (wired|[tn]-\w+)/g, "") + (wired && type ? ` wired t-${type} n-${shapes.size > 1 ? "mixed" : [...shapes][0]}` : "");
    port.parentElement.querySelector("small").textContent = text;
  };
  b.inputs.forEach((inp, i) => {
    const src = graph.edges.filter(e => e.to === n.id && e.port === i).map(source).filter(typeOf);
    const kinds = [...new Set(src.map(typeName))];
    paint(box.querySelector(`[data-port="${i}"]`), src.find(s => s.complex) ?? src[0], true, kinds.length ? kinds.join(" + ") : b.fallback[i] ? "ou une valeur" : (b.optional === true || b.optional?.includes?.(i)) ? "facultatif" : inp.accepts + (b.variadic ? ", plusieurs fils" : ""), src);
  });
  box.querySelectorAll(".port.out").forEach((p, k) => { const r = results[outKey(n.id, k)]; paint(p, r, true, typeOf(r) ? typeName(r) : ""); });
  const r = results[keyOf(n.id)];
  box.classList.remove("t-real", "t-complex");
  if (typeOf(r)) box.classList.add("t-" + typeOf(r));
}

const portAt = (id, sel) => {
  const p = layer.querySelector(`[data-id="${id}"] ${sel}`).getBoundingClientRect(), c = canvas.getBoundingClientRect();
  return [p.x + p.width / 2 - c.x, p.y + p.height / 2 - c.y];
};
const curve = ([x1, y1], [x2, y2]) => {
  const d = Math.max(40 * view.k, Math.abs(x2 - x1) / 2);
  return `M${x1},${y1}C${x1 + d},${y1} ${x2 - d},${y2} ${x2},${y2}`;
};
/** Ce qui passera dans un fil, avant même le premier calcul : complexe ou réel, vecteur ou non. */
function guess(id, out = 0, seen = new Set()) {
  const n = node(id), r = results[outKey(id, out)];
  if (typeOf(r)) return { complex: r.complex, vector: r.vector };
  if (r || !n || seen.has(id)) return null;
  seen = new Set(seen).add(id);
  const b = blocks[n.type];
  if (b.inputs[0]?.accepts === "données") return { complex: false, vector: false };
  if (n.type === "conditional" && out) return { complex: false, vector: false };
  const from = graph.edges.filter(e => e.to === id && !(n.type === "conditional" && e.port) && !(n.type === "where" && e.port === 0) && !(n.type === "given" && e.port === 1)).map(e => guess(e.from, e.out, seen)).filter(Boolean);
  if (b.panel || C.isCustom(n.type)) return null;
  if (!b.inputs.length) return { complex: ["complex_normal", "modulus"].includes(n.type) || n.type === "vector" && n.params.kind === "complex", vector: ["vector", "path", "chain", "dataset"].includes(n.type) || numeric(n.params.dim ?? 1) !== 1 };
  const complex = from.some(t => t.complex) && !(b.late || b.percent || ["threshold", "compare", "detect", "db", "joint", "distance", "roc", "qq", "likelihood", "power"].includes(n.type) || n.type === "apply" && ["abs", "abs2", "real", "imag", "phase"].includes(n.params.f));
  return { complex, vector: ["path", "linked", "stack"].includes(n.type) || from.some(t => t.vector) && !["reduce", "component", "threshold", "detect"].includes(n.type) };
}
let cut = null;          // au doigt, un fil se touche deux fois : on en frôle un trop facilement
function unplug(e, touch) {
  if (touch && cut !== e) {
    const text = "Touche encore ce fil pour le débrancher.";
    cut = e; drawWires(); status(text, true);
    return setTimeout(() => { if (cut === e) { cut = null; drawWires(); } if ($("#status").textContent === text) status(""); }, 4000);
  }
  cut = null; graph.edges.splice(graph.edges.indexOf(e), 1); status(""); changed();
}
/** Les blocs dont dépend le bloc sélectionné, directement ou non. */
function upstream(id) {
  const above = new Set(), todo = [id];
  for (const at of todo) for (const e of graph.edges) if (e.to === at && e.from !== id && !above.has(e.from)) { above.add(e.from); todo.push(e.from); }
  return above;
}
function drawWires() {
  around();
  const above = selected && !picked ? upstream(selected) : new Set();
  for (const box of layer.children) box.classList.toggle("upstream", above.has(box.dataset.id));
  wires.replaceChildren(...graph.edges.map(e => {
    const d = curve(portAt(e.from, `.out[data-out="${e.out ?? 0}"]`), portAt(e.to, `[data-port="${e.port}"]`));
    const t = guess(e.from, e.out), hit = svg("path", { d, class: "wire-hit" }), g = svg("g");
    hit.append(svg("title", {}, "Cliquer pour débrancher"));
    hit.addEventListener("click", ev => unplug(e, ev.pointerType === "touch"));
    g.append(hit, svg("path", { d, class: `wire${cut === e ? " cut" : ""}${t ? t.complex ? " t-complex" : " t-real" : ""}${t?.vector ? " vector" : ""}${source(e)?.nature === "point" && !source(e).vector ? " fixed" : ""}${above.has(e.from) && (e.to === selected || above.has(e.to)) ? " upstream" : ""}` }));
    return g;
  }));
}
function applyView() {
  canvas.classList.toggle("far", small.matches && view.k < 0.6);      // trop petit pour viser un champ
  layer.style.transform = `translate(${view.x}px,${view.y}px) scale(${view.k})`;
  drawWires();
}
function fit() {
  const boxes = [...layer.children].map(e => [e.offsetLeft, e.offsetTop, e.offsetLeft + e.offsetWidth, e.offsetTop + e.offsetHeight]);
  if (!boxes.length) { view = { x: 0, y: 0, k: 1 }; return applyView(); }
  const [x0, y0] = [0, 1].map(i => Math.min(...boxes.map(b => b[i])));
  const [x1, y1] = [2, 3].map(i => Math.max(...boxes.map(b => b[i])));
  const { width: w, height, top } = canvas.getBoundingClientRect(), chat = $("#chat"), bar = $("#over").offsetHeight;
  const h = (chat.hidden ? height - (small.matches ? 62 : 0) : Math.max(160 + bar, chat.getBoundingClientRect().top - top)) - bar;      // au-dessus de l'assistant
  const k = Math.max(0.2, Math.min(1, (w - 60) / (x1 - x0), (h - 60) / (y1 - y0)));
  view = { k, x: (w - (x1 + x0) * k) / 2, y: bar + (h - (y1 + y0) * k) / 2 };
  applyView();
}

// --- souris et clavier -------------------------------------------------------
let abort = null;       // arrête le glissement en cours quand un second doigt se pose
function drag(e, move, end) {
  const id = e.pointerId;
  abort = () => stop({ pointerId: id, type: "pointercancel" });
  const onMove = ev => ev.pointerId === id && move(ev);
  const stop = ev => {
    if (ev.pointerId !== id) return;
    abort = null;
    removeEventListener("pointermove", onMove); removeEventListener("pointerup", stop); removeEventListener("pointercancel", stop);
    end?.(ev);
  };
  addEventListener("pointermove", onMove); addEventListener("pointerup", stop); addEventListener("pointercancel", stop);
}
// Deux doigts : zoomer et déplacer.
const fingers = new Map();
canvas.addEventListener("pointerdown", e => {
  if (e.pointerType !== "touch") return;
  if (e.isPrimary) fingers.clear();
  fingers.set(e.pointerId, [e.clientX, e.clientY]);
  if (fingers.size < 2) return;
  e.stopPropagation(); e.preventDefault(); abort?.();
}, true);
addEventListener("pointermove", e => {
  if (!fingers.has(e.pointerId)) return;
  const before = [...fingers.values()].slice(0, 2);
  fingers.set(e.pointerId, [e.clientX, e.clientY]);
  if (fingers.size < 2) return;
  const after = [...fingers.values()].slice(0, 2), r = canvas.getBoundingClientRect();
  const mid = ([a, b]) => [(a[0] + b[0]) / 2 - r.x, (a[1] + b[1]) / 2 - r.y], gap = ([a, b]) => Math.hypot(a[0] - b[0], a[1] - b[1]) || 1;
  const [x0, y0] = mid(before), [x1, y1] = mid(after), k = Math.max(0.2, Math.min(2, view.k * gap(after) / gap(before)));
  view = { k, x: x1 - (x0 - view.x) * k / view.k, y: y1 - (y0 - view.y) * k / view.k };
  applyView();
});
for (const t of ["pointerup", "pointercancel"]) addEventListener(t, e => fingers.delete(e.pointerId));
// Le navigateur fait défiler le graphe pour montrer un champ sous le clavier : on en fait un déplacement.
canvas.addEventListener("scroll", () => {
  const { scrollLeft: x, scrollTop: y } = canvas;
  if (x || y) { canvas.scrollTo(0, 0); view.x -= x; view.y -= y; applyView(); }
});
// Relier sans glisser : toucher un port, puis l'autre (ou, depuis une sortie, le bloc visé).
let armed = null;
function arm(next) {
  document.querySelectorAll(".port.armed").forEach(p => p.classList.remove("armed"));
  if (armed && !next) status("");
  armed = next;
  if (next) { next.port.classList.add("armed"); status(next.out ? "Touche l'entrée ou le bloc à relier, ou ajoute un bloc : il sera relié." : "Touche la sortie à relier, ou ajoute un bloc : il sera relié."); }
}
const freeInput = box => {
  const ins = [...box.querySelectorAll(".port.in")];
  return ins.find(p => !graph.edges.some(g => g.to === box.dataset.id && g.port === +p.dataset.port)) ?? ins[0] ?? null;
};
/** L'entrée visée. Le champ « Valeur de B » mène à B ; au doigt, entre deux ports trop serrés, l'entrée libre passe avant celle déjà reliée. */
function aim(spot, box, touch) {
  const row = spot?.closest(".param[data-fill]"), exact = spot?.closest(".port.in");
  if (row) return box.querySelector(`[data-port="${row.dataset.fill}"]`);
  if (!exact) return freeInput(box);
  const near = [...box.querySelectorAll(".port.in")].some(p => p !== exact && Math.abs(p.getBoundingClientRect().y - exact.getBoundingClientRect().y) < 30);
  const used = graph.edges.some(g => g.to === box.dataset.id && g.port === +exact.dataset.port);
  return touch && near && used && !blocks[node(box.dataset.id).type].variadic ? freeInput(box) : exact;
}
/** Avale le clic simulé qui suit un toucher : il ouvrirait le clavier. */
function swallow() {
  const stop = e => { e.preventDefault(); e.stopPropagation(); };
  for (const t of ["mousedown", "click"]) { document.addEventListener(t, stop, true); setTimeout(() => document.removeEventListener(t, stop, true), 350); }
}
function tapPort(id, port) {
  const out = port.classList.contains("out"), from = armed;
  if (!from || from.id === id || from.out === out) return arm(from?.port === port ? null : { id, port, out });
  arm(null);
  from.out ? connect(from.id, id, +port.dataset.port, +from.port.dataset.out) : connect(id, from.id, +from.port.dataset.port, +port.dataset.out);
}
canvas.addEventListener("pointerdown", e => {
  if (e.button || e.target.closest(".wire-hit, #over, #around > *")) return;
  const box = e.target.closest(".node"), port = e.target.closest(".port");
  if (box && (picked || e.shiftKey && !port && !e.target.closest("input, select, button"))) {
    e.preventDefault();
    if (!picked) pick(selected ? [selected] : []);
    return moveChosen(e, box.dataset.id);
  }
  if (port) return wire(e, box.dataset.id, port);
  if (box) {
    const title = e.target.closest(".name[readonly]"), again = title && e.pointerType !== "mouse" && selected === box.dataset.id && !armed, was = selected === box.dataset.id;
    if (selected !== box.dataset.id) select(box.dataset.id);
    const landing = armed?.out && armed.id !== box.dataset.id && e.target.closest(".param[data-fill]");          // un fil attend : toucher « Valeur de B » le branche
    if (!title && !landing && e.target.closest("input, select, button, .keys label")) return;
    let still = true;
    e.preventDefault(); document.activeElement?.blur();
    const n = node(box.dataset.id), start = [e.clientX, e.clientY, n.x, n.y];
    return drag(e, ev => {
      if (still && Math.hypot(ev.clientX - e.clientX, ev.clientY - e.clientY) < 6) return;
      if (still) letGo();
      still = false;
      n.x = Math.round(start[2] + (ev.clientX - start[0]) / view.k); n.y = Math.round(start[3] + (ev.clientY - start[1]) / view.k);
      box.style.left = n.x + "px"; box.style.top = n.y + "px"; drawWires();
    }, ev => {
      changed({ redraw: false, compute: false });
      if (!still || ev.type !== "pointerup") return;
      const input = armed?.out && armed.id !== n.id && aim(e.target, box, e.pointerType !== "mouse");
      if (input) { if (landing && e.pointerType !== "mouse") swallow(); tapPort(n.id, input); } else if (armed?.out && armed.id !== n.id) { status(refusal(n), true); arm(null); } else if (concise && openNode !== n.id) setTimeout(() => {          // après le clic simulé, qui tomberait sur un réglage
        if (!node(n.id)) return;
        unfold(n.id); if (canvas.classList.contains("far")) zoomTo(n.id); else reveal(n.id);
      }, 80); else if (again) setTimeout(rename, 0, title); else if (was && canvas.classList.contains("far")) setTimeout(zoomTo, 80, n.id);     // après le clic simulé, qui ouvrirait le clavier
    });
  }
  document.activeElement?.blur();
  if (picked || e.shiftKey) return frame(e);
  const start = [e.clientX - view.x, e.clientY - view.y]; let moved = false;
  canvas.classList.add("panning");
  drag(e, ev => { moved ||= Math.hypot(ev.clientX - e.clientX, ev.clientY - e.clientY) > 5; view.x = ev.clientX - start[0]; view.y = ev.clientY - start[1]; applyView(); },
    ev => {
      canvas.classList.remove("panning");
      if (moved || ev.type !== "pointerup") return;
      const twice = performance.now() - tapped.at < 380 && Math.hypot(ev.clientX - tapped.x, ev.clientY - tapped.y) < 34;
      tapped = twice ? { at: 0, x: 0, y: 0 } : { at: performance.now(), x: ev.clientX, y: ev.clientY };
      arm(null); sheet(""); select(null);
      if (twice) picking.open({ x: ev.clientX, y: ev.clientY });          // deux touches sur le fond : la petite fenêtre des blocs
    });
});
let tapped = { at: 0, x: 0, y: 0 };
/** Autour du bloc choisi, sur téléphone : une flèche « + » de chaque côté pour ajouter un bloc déjà relié, et les gestes courants au-dessus. */
function around() {
  const zone = $("#around"), n = node(selected), box = n && layer.querySelector(`[data-id="${n.id}"]`);
  zone.hidden = !box || !!picked || !!document.body.dataset.sheet;
  if (zone.hidden) return;
  if (zone.dataset.id !== n.id) {
    zone.dataset.id = n.id;
    const plus = (out, label) => {
      const b = button("+", e => { const port = out ? box().querySelector(".port.out") : freeInput(box()); if (port) picking.open({ x: e.clientX, y: e.clientY, id: selected, port, out }); }, { className: out ? "after" : "before", title: label, "aria-label": label });
      return b;
    }, box = () => layer.querySelector(`[data-id="${selected}"]`);
    const look = button("", () => { const port = box()?.querySelector(".port.out"); if (port) addBeside("scope", { id: selected, port, out: true }); }, { className: "look", title: "Voir la courbe dans un Scope", "aria-label": "Ajouter un Scope relié" });
    look.innerHTML = icon("scope");
    zone.replaceChildren(plus(false, "Ajouter un bloc avant"), plus(true, "Ajouter un bloc après"), look, el("div", { className: "quick" },
      button("Résultat", () => sheet("detail")), button("Copier", () => { copy([selected]); paste(); }, { title: "Pose une copie du bloc" }), button("Supprimer", () => remove(selected))));
  }
  const [before, after, look, quick] = zone.children, k = view.k, x = view.x + box.offsetLeft * k, y = view.y + box.offsetTop * k, w = box.offsetWidth * k, h = box.offsetHeight * k, W = canvas.clientWidth, H = canvas.clientHeight, top = $("#over").offsetHeight;
  const put = (e, on, left, at) => { e.hidden = !on; e.style.left = left + "px"; e.style.top = at + "px"; };
  const port = c => { const p = box.querySelector(c)?.getBoundingClientRect(); return p ? p.top + p.height / 2 - canvas.getBoundingClientRect().top : 0; }, open = [...box.querySelectorAll(".port.in")].some(p => !graph.edges.some(g => g.to === n.id && g.port === +p.dataset.port)), seen = v => v > top - 10 && v < H + 10;
  const near = !small.matches || !canvas.classList.contains("far");          // vus de loin, ces boutons cacheraient les blocs voisins
  const yo = near && port(".port.out"), yi = near && port(".port.in");
  put(before, open && yi && seen(yi) && x > 0, Math.max(2, x - 58), yi - 18); put(after, yo && seen(yo) && x + w < W, Math.min(W - 38, x + w + 22), yo - 18);
  put(look, !after.hidden && seen(yo + 42), Math.min(W - 38, x + w + 22), yo + 24);
  const over = y - 46 > top ? y - 46 : y + h + 10;
  put(quick, small.matches && x + w > 0 && x < W && over > top && over < H - 40, Math.max(6, Math.min(x + w / 2 - quick.offsetWidth / 2, W - quick.offsetWidth - 6)), over);
}
/** L'entrée d'un nouveau bloc qui convient le mieux à ce fil : une condition va sur « condition », un entier sur « entier ». */
function bestInput(type, from, out) {
  const r = results[outKey(from, out)], source = blocks[node(from).type], yes = ((out ? source.outputs?.[out] : source.output) ?? "").includes("0 ou 1");
  const suits = ({ accepts }) => accepts === "0 ou 1" ? (yes ? 2 : 0) : accepts === "données" ? (node(from).type === "dataset" ? 2 : 0) : accepts === "entier" ? (r?.nature === "discrete" ? 2 : 0) : 1;
  const scores = blocks[type].inputs.map(suits);
  return scores.indexOf(Math.max(...scores));
}
/** Un port est choisi : le nouveau bloc se pose à côté, déjà relié. À droite d'une sortie, à gauche d'une entrée. */
function addBeside(type, { id, port, out }) {
  tighten();
  const b = blocks[type], box = layer.querySelector(`[data-id="${id}"]`), w = b.panel ? 340 : 248, h = b.panel ? 460 : tight() ? 268 : 380, gap = 62;
  const x = out ? box.offsetLeft + box.offsetWidth + gap : box.offsetLeft - w - gap;
  const [, y] = below(x, box.offsetTop, w, h);
  const fits = out ? b.inputs.length > 0 : !b.panel, k = out ? +port.dataset.out : +port.dataset.port;
  arm(null);
  insert(type, b.label, defaults(b), x, y, fits && (made => out ? connect(id, made, bestInput(type, id, k), k) : connect(made, id, k)) || null);
  if (small.matches) sheet("");
  reveal(selected, id);
  if (!fits) { const text = `« ${b.label} » n'a pas ${out ? "d'entrée" : "de sortie"} : posé à côté, sans fil.`; status(text, true); setTimeout(() => $("#status").textContent === text && status(""), 4000); }
}
/** Décale la vue, et recule s'il le faut, juste assez pour voir ces blocs ensemble. */
function reveal(...ids) {
  const edge = 24, boxes = ids.map(id => layer.querySelector(`[data-id="${id}"]`)), w = canvas.clientWidth, top = $("#over").offsetHeight, h = canvas.clientHeight - top - (small.matches ? 74 : 32);          // le bandeau occupe le haut, la légende le bas
  const x0 = Math.min(...boxes.map(b => b.offsetLeft)), y0 = Math.min(...boxes.map(b => b.offsetTop)), x1 = Math.max(...boxes.map(b => b.offsetLeft + b.offsetWidth)), y1 = Math.max(...boxes.map(b => b.offsetTop + b.offsetHeight));
  const k = Math.min(small.matches ? 1 : view.k, Math.max(0.35, Math.min((w - 2 * edge) / (x1 - x0), (h - 2 * edge) / (y1 - y0))));
  const place = (at, from, size, room) => { const start = at + from * k; return start < edge || size * k > room - 2 * edge ? edge - from * k : Math.min(at, room - edge - size * k - from * k); };
  view = { k, x: place(view.x, x0, x1 - x0, w), y: top + place(view.y - top, y0, y1 - y0, h) };
  applyView();
}
/** Blocs choisis : glisser l'un d'eux les déplace tous, le toucher l'ajoute ou le retire. */
function moveChosen(e, id) {
  let from = null;
  drag(e, ev => {
    const dx = ev.clientX - e.clientX, dy = ev.clientY - e.clientY;
    if (!from) {
      if (Math.hypot(dx, dy) < 6) return;
      if (!picked.has(id)) { picked.add(id); showPicked(); }
      from = [...picked].map(i => [node(i), layer.querySelector(`[data-id="${i}"]`), node(i).x, node(i).y]);
    }
    for (const [n, box, x, y] of from) {
      n.x = Math.round(x + dx / view.k); n.y = Math.round(y + dy / view.k);
      box.style.left = n.x + "px"; box.style.top = n.y + "px";
    }
    drawWires();
  }, ev => { if (from) changed({ redraw: false, compute: false }); else if (ev.type === "pointerup") toggle(id); });
}
/** Un rectangle sur le fond choisit tous les blocs qu'il touche, en plus de ceux déjà choisis. */
function frame(e) {
  e.preventDefault();
  const c = canvas.getBoundingClientRect(), before = [...picked ?? []], box = el("div", { id: "frame" });
  const nodes = [...layer.querySelectorAll(".node")].map(n => [n.dataset.id, n.getBoundingClientRect()]);
  let moved = false;
  drag(e, ev => {
    if (!moved && Math.hypot(ev.clientX - e.clientX, ev.clientY - e.clientY) < 6) return;
    if (!moved) { moved = true; canvas.append(box); }
    const [x0, x1] = [e.clientX, ev.clientX].sort((a, b) => a - b), [y0, y1] = [e.clientY, ev.clientY].sort((a, b) => a - b);
    Object.assign(box.style, { left: x0 - c.x + "px", top: y0 - c.y + "px", width: x1 - x0 + "px", height: y1 - y0 + "px" });
    pick([...before, ...nodes.filter(([, r]) => r.left < x1 && r.right > x0 && r.top < y1 && r.bottom > y0).map(([id]) => id)]);
  }, ev => {
    box.remove();
    if (ev.type === "pointercancel") return pick(before.length ? before : null);         // un deuxième doigt : on zoome
    if (moved ? !picked.size : ev.pointerType === "mouse") pick(null);          // un clic dans le vide quitte la sélection
  });
}
/** Le bloc n'a pas d'entrée, ou plus une seule de libre : on le dit, au lieu de ne rien faire. */
const refusal = n => !blocks[n.type].inputs.length ? `« ${n.name} » n'a pas d'entrée : ses réglages sont des nombres fixes.` : `« ${n.name} » n'a plus d'entrée libre : retire d'abord un fil.`;
function wire(e, id, port) {
  e.preventDefault();
  const out = port.classList.contains("out"), c = canvas.getBoundingClientRect();
  const here = portAt(id, out ? `.out[data-out="${port.dataset.out}"]` : `[data-port="${port.dataset.port}"]`);
  const ghost = svg("path", { class: "wire" }); wires.append(ghost);
  // On peut lâcher n'importe où sur le bloc : l'entrée libre la plus logique est prise.
  const find = ev => {
    const t = document.elementFromPoint(ev.clientX, ev.clientY), box = t?.closest(".node");
    if (!box || box.dataset.id === id) return null;
    if (!out) return t.closest(".port.out") ?? box.querySelector(".out");
    return aim(t, box, ev.pointerType !== "mouse");
  };
  let target = null;
  drag(e, ev => {
    const p = [ev.clientX - c.x, ev.clientY - c.y];
    ghost.setAttribute("d", out ? curve(here, p) : curve(p, here));
    target?.classList.remove("target"); target = find(ev); target?.classList.add("target");
  }, ev => {
    ghost.remove(); target?.classList.remove("target");
    if (ev.type === "pointerup" && Math.hypot(ev.clientX - e.clientX, ev.clientY - e.clientY) < 6) return tapPort(id, armed?.out && armed.id !== id && !out ? aim(port, port.closest(".node"), e.pointerType !== "mouse") : port);
    if (ev.type === "pointercancel") return;
    if (!(target = find(ev))) {
      const box = out && document.elementFromPoint(ev.clientX, ev.clientY)?.closest(".node"), n = box && box.dataset.id !== id && node(box.dataset.id);
      // Le bloc n'a pas d'entrée, ou plus une seule de libre : on le dit, au lieu de ne rien faire.
      if (n) status(refusal(n), true);
      return;
    }
    const other = target.closest(".node").dataset.id;
    out ? connect(id, other, +target.dataset.port, +port.dataset.out) : connect(other, id, +port.dataset.port, +target.dataset.out);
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
  if (e.key === "Escape" && picked && !e.target.closest("dialog")) return pick(null);
  // Un texte sélectionné garde le copier habituel ; sinon Ctrl+C copie le bloc, même depuis un de ses champs.
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "c" && chosenIds().length && !e.target.closest("dialog, #palette, #inspector")) {
    const f = e.target, inField = f.matches("input, textarea") && f.selectionStart !== f.selectionEnd;
    if (inField || String(getSelection())) return;
    e.preventDefault(); if (f !== document.body) f.blur();
    return copy();
  }
  if (e.target.closest("input, select, textarea, dialog")) return;
  if ((e.key === "Delete" || e.key === "Backspace") && chosenIds().length) { e.preventDefault(); picked?.size ? removeAll(chosenIds()) : remove(selected); }
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "a" && graph.nodes.length) { e.preventDefault(); pick(graph.nodes.map(n => n.id)); }
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "v" && copied) { e.preventDefault(); paste(); }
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
// Bornes verticales ; des valeurs toutes égales sont placées au milieu, à partir de 0.
function extent(p) {
  const lo = Math.min(...p.lo), hi = Math.max(...p.hi);
  return hi - lo > 1e-9 * Math.abs(hi) ? [lo, hi] : hi ? [Math.min(0, 2 * hi), Math.max(0, 2 * hi)] : [-1, 1];
}
// Intervalle 5–95 % et médiane de chaque composante d'un vecteur.
function bands(s, p, W, H, l, r, t, b) {
  const n = p.mid.length, step = (W - l - r) / n, [lo, hi] = extent(p);
  const X = i => l + (i + .5) * step, Y = y => H - b - (y - lo) / (hi - lo || 1) * (H - t - b);
  if (step >= 5) p.mid.forEach((y, i) => s.append(
    svg("line", { x1: X(i), x2: X(i), y1: Y(p.lo[i]), y2: Y(p.hi[i]), class: "range", "stroke-width": Math.min(12, step - 2) }),
    svg("circle", { cx: X(i), cy: Y(y), r: Math.min(4, step / 3), class: "mid" })));
  else s.append(svg("path", { class: "area", style: "opacity:.3", d: path([...p.hi.map((y, i) => [X(i), Y(y)]), ...p.lo.map((y, i) => [X(i), Y(y)]).reverse()]) + "Z" }),
    svg("path", { class: "line", d: path(p.mid.map((y, i) => [X(i), Y(y)])) }));
  return { X, Y, lo, hi, step };
}
function tipAt(e, value, ...rest) {
  const tip = $("#tip");
  tip.replaceChildren(el("b", {}, value), ...rest); tip.hidden = false;
  tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = e.clientY - 24 + "px";
}
function bandChart(r) {
  const W = 348, H = 220, L = 46, B = 24, s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "Intervalle 5 à 95 % et médiane par élément ; valeurs dans la table plus bas." });
  const p = r.plot, [lo, hi] = extent(p), y0 = y => H - B - (y - lo) / (hi - lo || 1) * (H - B - 10);
  for (const t of ticks(lo, hi, 4)) s.append(svg("line", { x1: L, x2: W - 10, y1: y0(t), y2: y0(t), class: "gridline" }), svg("text", { x: L - 6, y: y0(t) + 4, "text-anchor": "end" }, fmt(t, 3)));
  const { X, step } = bands(s, p, W, H, L, 10, 10, B);
  for (const t of ticks(1, Math.max(2, r.dim), 6)) if (Number.isInteger(t) && t >= 1 && t <= r.dim) s.append(svg("text", { x: X(t - 1), y: H - 7, "text-anchor": "middle" }, t));
  s.addEventListener("pointermove", e => {
    const b = s.getBoundingClientRect(), i = Math.max(0, Math.min(r.dim - 1, Math.floor(((e.clientX - b.x) * W / b.width - L) / step)));
    tipAt(e, fmt(p.mid[i]), `médiane, élément ${i + 1}`, el("br"), `5 à 95 % : ${fmt(p.lo[i])} à ${fmt(p.hi[i])}`);
  });
  s.addEventListener("pointerleave", () => $("#tip").hidden = true);
  return s;
}
const rgb = v => { const c = el("canvas", { width: 1, height: 1 }).getContext("2d"); c.fillStyle = v; c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data]; };
function heatmap(r) {
  // Une couleur calculée par le navigateur suit le thème clair ou sombre.
  const probe = el("i"); document.body.append(probe);
  const css = v => { probe.style.color = `var(${v})`; return rgb(getComputedStyle(probe).color); };
  const mid = css("--mid"), pos = css("--complex"), neg = css("--neg"); probe.remove();
  const n = r.dim, cell = Math.ceil(348 / n), c = el("canvas", { width: n * cell, height: n * cell, className: "heat", role: "img", "aria-label": "Corrélations entre éléments" }), g = c.getContext("2d");
  const gap = cell > 12 ? 2 : 0;
  r.corr.forEach((row, i) => row.forEach((v, j) => {
    const to = v < 0 ? neg : pos, a = Math.min(1, Math.abs(v));
    g.fillStyle = `rgb(${[0, 1, 2].map(k => Math.round(mid[k] + (to[k] - mid[k]) * a)).join(" ")})`;
    g.fillRect(j * cell, i * cell, cell - gap, cell - gap);
  }));
  c.addEventListener("pointermove", e => {
    const b = c.getBoundingClientRect(), at = v => Math.max(0, Math.min(n - 1, Math.floor(v * n)));
    const j = at((e.clientX - b.x) / b.width), i = at((e.clientY - b.y) / b.height);
    tipAt(e, fmt(r.corr[i][j], 3), `éléments ${i + 1} et ${j + 1}`);
  });
  c.addEventListener("pointerleave", () => $("#tip").hidden = true);
  const bar = el("i"); bar.style.background = r.complex ? "linear-gradient(90deg, var(--mid), var(--complex))" : "linear-gradient(90deg, var(--neg), var(--mid), var(--complex))";
  return [c, el("div", { className: "scale" }, r.complex ? "0" : "−1", bar, "1")];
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
        const csv = await post("/api/sample", { graph: payload(), nodes: ids(), n: +draws.n, seed: draws.seed === "" ? null : +draws.seed });
        download(csv, (ids().length > 1 ? "tirages" : n.name) + ".csv", "text/csv");
      } catch (e) { status(e.message, true); }
      b.disabled = false;
    };
    return b;
  };
  return [el("h2", {}, "Tirer des points (CSV)"),
    el("div", { className: "ask" }, el("label", {}, "Points ", count), el("label", {}, "Graine ", seed)),
    el("div", { className: "ask" }, get("Ce bloc", () => [keyOf(n.id)]),
      get("Tous les blocs, mêmes tirages", () => graph.nodes.filter(m => results[m.id] && !results[m.id].error).map(m => m.id)))];
}
const path = pts => "M" + pts.map(p => p.map(v => v.toFixed(2)).join(",")).join("L");
function sparkline(p) {
  const W = 194, H = 52, s = svg("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
  if (p.kind === "bands") { bands(s, p, W, H, 2, 2, 3, 3); return s; }
  if (p.kind === "points") {
    const { X, Y } = plane(p, W, H, { l: 2, r: 2, t: 2, b: 2 });
    s.append(...p.x.slice(0, 250).map((x, i) => svg("circle", { cx: X(x), cy: Y(p.y[i]), r: 1, class: "dot" })));
    return s;
  }
  s.setAttribute("class", "peek");
  const [a, b] = range(p), X = x => 13 + (x - a) / (b - a) * (W - 26);
  const top = Math.max(...p.y) || 1, Y = y => H - 1 - y / top * (H - 4);
  const bars = marks(s, p, p.y, X, Y, H - 1, barWidth(p.x, (W - 26) / (b - a)));
  s.append(svg("line", { x1: 0, x2: W, y1: H - .5, y2: H - .5, class: "axis" }));
  readable(s, p, p.y, { X, Y, W, H, top: 0, base: H, bars });
  return s;
}
/** Survoler ou toucher un dessin : la barre la plus proche s'allume et une bulle donne sa probabilité. */
function readable(s, p, ys, { X, Y, W, H, top, base, bars, cdf }) {
  const cross = svg("line", { y1: top, y2: base, class: "cross", visibility: "hidden" }), tip = $("#tip"); s.append(cross);
  let at = -1;
  const place = () => { const r = s.getBoundingClientRect(), k = Math.min(r.width / W, r.height / H); return { k, x: r.x + (r.width - W * k) / 2, y: r.y + (r.height - H * k) / 2 }; };
  const show = i => {
    bars?.[at]?.classList.remove("hot"); at = i; bars?.[i].classList.add("hot");
    if (!bars) { cross.setAttribute("x1", X(p.x[i])); cross.setAttribute("x2", X(p.x[i])); cross.setAttribute("visibility", "visible"); }
    const x = fmt(p.x[i]), upTo = `P(X ≤ ${fmt(p.x[i] + (p.kind === "histogram" ? p.width / 2 : 0))})`;
    tip.replaceChildren(...(p.kind === "bars" && !cdf ? [el("b", {}, pct(p.y[i])), `P(X = ${x})`, el("br"), `${upTo} : ${pct(p.cdf[i])}`]
      : [el("b", {}, pct(p.cdf[i])), upTo, ...(cdf ? [] : [el("br"), `densité : ${fmt(p.y[i], 3)}`])]));
    tip.hidden = false;
    const { k, x: left, y } = place(), tall = tip.offsetHeight, spot = y + Y(ys[i]) * k;
    tip.style.left = Math.max(8, Math.min(left + X(p.x[i]) * k + 12, innerWidth - tip.offsetWidth - 8)) + "px";
    tip.style.top = Math.max(8, Math.min(spot - tall - 6, innerHeight - tall - 8)) + "px";
  };
  const hide = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); bars?.[at]?.classList.remove("hot"); at = -1; };
  s.addEventListener("pointermove", e => {
    if (e.buttons && s.classList.contains("peek")) return;          // on déplace le bloc
    const { k, x: left } = place(), x = (e.clientX - left) / k;
    let best = 0; p.x.forEach((v, i) => { if (Math.abs(X(v) - x) < Math.abs(X(p.x[best]) - x)) best = i; });
    show(best);
  });
  s.addEventListener("pointerleave", hide); s.addEventListener("blur", hide);
  s.addEventListener("keydown", e => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (d) { e.preventDefault(); show(Math.max(0, Math.min(p.x.length - 1, at < 0 ? 0 : at + d))); }
  });
}
// Au doigt, il n'y a pas de survol : toucher un dessin ouvre sa bulle, qui reste jusqu'au geste suivant.
let held = null;
function letGo() { const s = held; held = null; s?.dispatchEvent(new PointerEvent("pointerleave")); }
document.addEventListener("pointerdown", e => {
  letGo();
  const s = e.pointerType !== "mouse" && e.target.closest?.("svg.chart, svg.peek, canvas");
  if (!s) return;
  s.dispatchEvent(new PointerEvent("pointermove", { clientX: e.clientX, clientY: e.clientY }));
  held = s;
}, true);
document.addEventListener("pointerleave", e => { if (e.isTrusted && e.pointerType !== "mouse") e.stopPropagation(); }, true);
document.addEventListener("pointercancel", letGo, true);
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
  s.append(svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" }));
  readable(s, p, ys, { X, Y, W, H, top: T, base: H - B, bars, cdf: mode === "cdf" });
  return s;
}

const prob = p => p > 0 && p < 1e-3 || p > 0.9999 && p < 1 ? (p < .5 ? fmt(p, 3) : "> 0,9999") : fmt(p);
// --- comparer deux lois (versus.py) ---------------------------------------------------
const MEASURES = { ks: "Kolmogorov", tv: "Variation totale", w1: "Wasserstein", kl: "Kullback-Leibler" };
const LINKS = { pearson: "Corrélation", spearman: "Corrélation des rangs", explained: "Y expliqué par X" };
const VERSUS = {
  distance: { label: d => MEASURES[d.measure] }, roc: { label: () => "Aire" }, qq: { label: () => "Corrélation" },
  joint: { label: d => LINKS[d.measure] },
  likelihood: { label: d => d.complex ? "P(A | z)" : `P(A | x = ${fmt(d.at)})` }, power: { label: () => "Puissance" },
};
const versusValue = r => ["likelihood", "power"].includes(r.versus.kind) || r.versus.measure === "explained" ? pct(r.versus.value) : fmt(r.versus.value);
/** Les deux entrées, comme des tracés de Scope : A en bleu, B en orange. */
const sides = n => [0, 1].map(port => { const e = graph.edges.find(e => e.to === n.id && e.port === port), r = e && source(e); return r && !r.error && (r.plot?.cdf || r.complex) ? { name: `${"AB"[port]} : ${node(e.from).name}`, color: `var(--c${port + 1})`, r, why: "", cut: null, radius: null, edge: {} } : null; });
/** Une courbe (ou des points) y(x) sur des axes simples, avec un point remarquable et une bulle. */
function curveChart({ x, y, points, diagonal, mark, level, at, unit, log, xlab, ylab, ticksX, say, label, bands: zones = [] }, small) {
  const [W, H, L, R, T, B] = small ? [194, 52, 3, 3, 4, 2] : [348, 240, 50, 12, 12, 38], u = v => log ? Math.log(v) : v;
  let [a, b] = [Math.min(...x, ...(mark ? [mark[0]] : [])), Math.max(...x, ...(mark ? [mark[0]] : []))], [c, d] = unit ? [0, 1] : [Math.min(...y), Math.max(...y)];
  if (diagonal && !unit) [a, b, c, d] = [Math.min(a, c), Math.max(b, d), Math.min(a, c), Math.max(b, d)];
  if (a === b) { a -= 1; b += 1; }
  if (c === d) { c -= 1; d += 1; }
  const X = v => L + (u(v) - u(a)) / (u(b) - u(a)) * (W - L - R), Y = v => H - B - (v - c) / (d - c) * (H - T - B);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, ...(small ? { "aria-hidden": "true" } : { class: "chart scope", role: "img", "aria-label": label }) });
  for (const [p, q, color] of zones) s.append(svg("rect", { x: X(p), y: T, width: Math.max(X(q) - X(p), 1), height: H - T - B, style: `fill: ${color}; opacity: .13` }));
  if (!small) {
    for (const t of ticks(c, d, 4)) if (t <= d + 1e-12) s.append(svg("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), class: "gridline" }), svg("text", { x: L - 6, y: Y(t) + 4, "text-anchor": "end" }, unit === "%" ? pct(t) : fmt(t, 3)));
    const marks = log ? [2, 5, 10, 20, 50, 100, 200, 500, 1e3, 2e3, 5e3, 1e4, 1e5, 1e6, 1e7].filter(t => t >= a && t <= b) : ticks(a, b, 5);
    for (const t of marks) if (t <= b + 1e-12) s.append(svg("text", { x: X(t), y: H - 22, "text-anchor": "middle" }, fmt(t)));
    s.append(svg("text", { x: (L + W - R) / 2, y: H - 5, "text-anchor": "middle" }, xlab));
  }
  s.append(svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" }));
  if (diagonal) s.append(svg("line", { x1: X(a), y1: Y(unit ? 0 : a), x2: X(b), y2: Y(unit ? 1 : b), class: "guide" }));
  if (level !== undefined) s.append(svg("line", { x1: L, x2: W - R, y1: Y(level), y2: Y(level), class: "guide" }));
  if (at !== undefined) s.append(svg("line", { x1: X(at), x2: X(at), y1: T, y2: H - B, class: "guide" }));
  if (points) s.append(...x.map((v, i) => svg("circle", { cx: X(v), cy: Y(y[i]), r: small ? 1.3 : 2.2, class: "dot" })));
  else s.append(svg("path", { class: "line", d: path(x.map((v, i) => [X(v), Y(y[i])])) }));
  if (mark) s.append(svg("circle", { cx: X(mark[0]), cy: Y(mark[1]), r: small ? 3 : 5, class: "mid" }));
  if (small) return s;
  const cross = svg("circle", { r: 4, class: "bead", visibility: "hidden" }); s.append(cross);
  s.addEventListener("pointermove", e => {
    if (e.buttons) return;
    const box = s.getBoundingClientRect(), px = (e.clientX - box.x) * W / box.width, py = (e.clientY - box.y) * H / box.height;
    let i = 0, best = Infinity;       // sur une montée verticale, la hauteur départage
    x.forEach((v, j) => { const far = Math.abs(X(v) - px) + .2 * Math.abs(Y(y[j]) - py); if (far < best) { best = far; i = j; } });
    cross.setAttribute("cx", X(x[i])); cross.setAttribute("cy", Y(y[i])); cross.setAttribute("visibility", "visible");
    tipAt(e, ...say(i));
  });
  s.addEventListener("pointerleave", () => { $("#tip").hidden = true; cross.setAttribute("visibility", "hidden"); });
  return s;
}
/** Zones de x où A, puis B, est le plus probable. */
function zonesOf(d) {
  const out = [], n = d.x.length;
  for (let i = 0; i < n; i++) {
    const c = d.y[i] > .5 ? "var(--c1)" : d.y[i] < .5 ? "var(--c2)" : "transparent", from = i ? (d.x[i - 1] + d.x[i]) / 2 : d.x[0], to = i < n - 1 ? (d.x[i] + d.x[i + 1]) / 2 : d.x[n - 1];
    if (out.at(-1)?.[2] === c) out.at(-1)[1] = to; else out.push([from, to, c]);
  }
  return out;
}
/** Le nuage des couples (X, Y), et Y moyen selon X. Peu de valeurs possibles : une bulle par couple, d'aire proportionnelle à sa probabilité. */
function jointChart(n, d, small) {
  const [W, H, L, R, T, B] = small ? [194, 130, 3, 3, 3, 3] : [348, 300, 50, 12, 12, 38], pad = (a, b) => { const p = (b - a) * .06; return [a - p, b + p]; };
  const [a, b] = pad(d.box[0], d.box[1]), [c, e] = pad(d.box[2], d.box[3]), X = v => L + (v - a) / (b - a) * (W - L - R), Y = v => H - B - (v - c) / (e - c) * (H - T - B);
  const names = [0, 1].map(port => { const w = graph.edges.find(w => w.to === n.id && w.port === port); return w ? node(w.from).name + (source(w)?.complex ? ` (${{ abs: "module", real: "partie réelle", imag: "partie imaginaire" }[d.part]})` : "") : "XY"[port]; });
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart scope" + (small ? " mini" : ""), role: "img", "aria-label": `${names[1]} selon ${names[0]}` });
  if (!small) {
    for (const t of ticks(c, e, 5)) s.append(svg("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), class: "gridline" }), svg("text", { x: L - 6, y: Y(t) + 4, "text-anchor": "end" }, fmt(t, 3)));
    for (const t of ticks(a, b, 5)) s.append(svg("line", { x1: X(t), x2: X(t), y1: T, y2: H - B, class: "gridline" }), svg("text", { x: X(t), y: H - 21, "text-anchor": "middle" }, fmt(t, 3)));
    s.append(svg("text", { x: (L + W - R) / 2, y: H - 5, "text-anchor": "middle" }, "X : " + names[0]));
  }
  const g = svg("g", { style: "--series: var(--c1)" });
  if (d.cells) {
    const gap = i => { const v = [...new Set(d.cells.map(q => q[i]))].sort((p, q) => p - q); return Math.min(...v.slice(1).map((x, k) => x - v[k])); };
    const most = Math.max(...d.cells.map(q => q[2])), r = Math.max(1.5, Math.min(16, .45 * Math.min(X(gap(0)) - X(0), Y(0) - Y(gap(1)))));
    for (const [x, y, p] of d.cells) g.append(svg("circle", { cx: X(x), cy: Y(y), r: r * Math.sqrt(p / most), class: "dot" }, svg("title", {}, `X = ${fmt(x)}, Y = ${fmt(y)} : ${pct(p)}`)));
  } else d.points[0].slice(0, small ? 400 : 1500).forEach((x, i) => g.append(svg("circle", { cx: X(x), cy: Y(d.points[1][i]), r: small ? 1.3 : 1.8, class: "dot" })));
  const [xs, ys] = d.follow, seen = xs.map((x, i) => [x, ys[i]]).filter(([x, y]) => x >= a && x <= b && y >= c && y <= e);
  s.append(g, svg("path", { class: "line", style: "--series: var(--c2)", d: path(seen.map(([x, y]) => [X(x), Y(y)])) }));
  return s;
}
/** Une phrase sur le lien, d'après les trois mesures. */
function linkText(d) {
  const short = v => fmt(+v.toFixed(2) + 0), r = d.pearson, [yx, xy] = d.explained, best = Math.max(yx, xy), way = r > 0 ? "augmentent ensemble" : "vont en sens contraire";
  if (d.independent) return "Indépendantes : X et Y n'ont aucun tirage en commun. Connaître l'une n'apprend rien sur l'autre.";
  if (best > .1 && r * r < .25 * best) return `Liées, mais pas par une droite : la corrélation (${short(r)}) passe à côté. ${yx >= xy ? `Connaître X explique ${pct(yx)} des variations de Y.` : `Connaître Y explique ${pct(xy)} des variations de X.`}`;
  if (Math.abs(r) < .05 && Math.abs(d.spearman) < .05 && best < .02) return "Pas de lien visible en moyenne. L'une peut pourtant encore changer la dispersion de l'autre : regarde le nuage.";
  return `X et Y ${way}${Math.abs(r) > .8 ? ", fortement" : Math.abs(r) < .3 ? ", faiblement" : ""}.`;
}
function versusChart(n, d, small) {
  if (d.kind === "joint") return jointChart(n, d, small);
  const inPlane = extra => { const list = sides(n); if (list.some(t => !t?.r.complex)) return null; const s = scopePlane(list, !small, extra); if (small) s.classList.add("mini"); return s; };
  if (d.complex && d.kind === "distance") return inPlane(d.measure === "ks" ? { line: d } : {});
  if (d.complex && d.kind === "likelihood") return inPlane({ map: d.map, mark: [d.at, d.at_im] });
  if (d.complex && d.kind === "roc" && !small) return curveChart({ x: d.x, y: d.y, unit: "1", diagonal: true, mark: [d.best.x, d.best.y], label: "Courbe ROC", xlab: "A pris pour B (en hauteur : B reconnu)", say: i => ["B reconnu : " + pct(d.y[i]), "A pris pour B : " + pct(d.x[i])] }, false);
  if (d.kind === "distance") {
    const list = sides(n);
    if (list.some(t => !t)) return null;
    const view = ["ks", "w1"].includes(d.measure) ? "cdf" : "y";
    if (d.measure === "ks") list.push({ name: "Plus grand écart", note: "Plus grand écart en", color: "var(--ink-2)", r: {}, why: "", cut: d.at, radius: null });
    const s = scopeChart(list, view, !small);
    if (small) s.classList.add("mini");
    return s;
  }
  if (d.kind === "roc") return curveChart({ x: d.x, y: d.y, unit: "1", diagonal: true, mark: [d.best.x, d.best.y], label: "Courbe ROC", xlab: "P(A > s), fausse alarme",
    say: i => ["P(B > s) = " + prob(d.y[i]), "pour P(A > s) = " + prob(d.x[i])] }, small);
  if (d.kind === "qq") return curveChart({ x: d.x, y: d.y, points: true, diagonal: true, label: "Quantiles de B selon ceux de A", xlab: "Quantiles de A (en hauteur : ceux de B)",
    say: i => [`Quantile à ${pct(d.p[i])}`, `A : ${fmt(d.x[i])}`, el("br"), `B : ${fmt(d.y[i])}`] }, small);
  if (d.kind === "likelihood") return curveChart({ x: d.x, y: d.y, unit: "%", points: d.bars, level: .5, mark: [d.at, d.value], bands: zonesOf(d), label: "Probabilité que x vienne de A", xlab: "Valeur observée x",
    say: i => ["P(A | x) = " + pct(d.y[i]), "x = " + fmt(d.x[i])] }, small);
  return curveChart({ x: d.x, y: d.y, unit: "%", log: true, level: d.goal, mark: [d.n, d.value], label: "Puissance selon le nombre de mesures", xlab: "Mesures de chaque (échelle logarithmique)",
    say: i => ["Puissance " + pct(d.y[i]), `avec ${fmt(d.x[i])} mesures de chaque`] }, small);
}
const SENSE = {
  ks: "Le plus grand écart entre les deux cumuls. 0 : lois identiques. 1 : aucune valeur en commun.",
  tv: "La part des deux lois qui ne se recouvre pas. 0 : lois identiques. 1 : aucune valeur en commun.",
  w1: "De combien il faut déplacer les valeurs, en moyenne, pour passer de A à B. Dans l'unité de A et B.",
  kl: "L'information perdue en prenant B à la place de A, en nats. Échanger A et B change le résultat.",
};
const PLANE = {
  ks: "Coupe le plan en deux par une droite : c'est le plus grand écart possible entre la part de A et la part de B d'un côté. 0 : lois identiques.",
  w1: "De combien il faut déplacer les valeurs, en moyenne, dans la direction du plan où A et B diffèrent le plus.",
};
const PARTS = { abs: "modules", real: "parties réelles", imag: "parties imaginaires" };
/** Ce qui change quand A et B sont complexes : la règle de décision est une région du plan, plus un seuil. */
function inspectPlane(n, r, stat, stats, say, chart, keys) {
  const d = r.versus, out = [];
  if (d.kind === "distance") {
    const turn = d.angle * 180 / Math.PI;
    out.push(stats(stat(MEASURES[d.measure], fmt(d.value)), d.angle === undefined ? stat("Calcul", r.exact ? "exact" : "simulé") : stat("Direction", fmt(Math.abs(turn) < 1e-9 ? 0 : turn, 3) + "°")), say(PLANE[d.measure] ?? SENSE[d.measure]));
    if (d.measure === "ks") out.push(say(`D'un côté de la droite : ${pct(d.fa)} de A et ${pct(d.fb)} de B.`));
    if (chart) out.push(el("h2", {}, "A et B dans le plan"), chart, keys);
    if (!r.exact && d.floor > 0) out.push(say(`Le hasard de la simulation compte pour environ ${fmt(d.floor, 2)}.`));
  } else if (d.kind === "roc") {
    const list = sides(n), b = d.best;
    out.push(stats(stat("Aire", fmt(d.value)), stat("B reconnu", pct(b.right)), stat("Erreurs", pct(d.error))),
      say(`Meilleure règle : choisir, en chaque point du plan, la plus probable des deux. Elle reconnaît B dans ${pct(b.right)} des cas, et prend A pour B dans ${pct(b.wrong)} des cas. « Erreurs » suppose A et B aussi fréquents.`),
      ...(list.every(t => t?.r.complex) ? [el("h2", {}, "Où choisir A, où choisir B"), scopePlane(list, true, { map: d.map }), keys] : []),
      el("h2", {}, "Courbe ROC"), chart, say("Aucune règle ne passe au-dessus de cette courbe. La diagonale : A et B impossibles à distinguer."));
  } else {
    out.push(stats(stat("P(A | z)", pct(d.value)), stat("Rapport A / B", d.ratio === null ? "∞" : fmt(d.ratio)), stat("Erreur minimale", pct(d.error))),
      say(d.value === .5 ? "Cette valeur ne permet pas de trancher." : `z = ${mean({ complex: true, mean: [d.at, d.at_im] })} vient plutôt de ${d.value > .5 ? "A" : "B"}.`),
      say("Erreur minimale : la part de valeurs mal attribuées, même avec la meilleure règle."),
      ...(chart ? [el("h2", {}, "Où A l'emporte, où B l'emporte"), chart, keys, say("Le fond prend la couleur de la loi la plus probable. Le rond noir est la valeur observée z.")] : []));
  }
  return [...out, say(r.exact ? "Calcul exact." : "Simulé.")];
}
function inspectVersus(n, r) {
  const d = r.versus, stat = (l, v) => el("div", {}, el("span", {}, l), el("b", {}, v)), stats = (...s) => el("div", { className: "stats" + (s.length === 2 ? " two" : "") }, ...s), say = t => el("p", {}, t);
  const key = (color, text) => { const i = el("i"); i.style.background = color; return el("div", { className: "key" }, i, el("span", {}, text)); };
  const chart = versusChart(n, d, false), out = [], both = [0, 1].map(p => { const e = graph.edges.find(e => e.to === n.id && e.port === p); return e ? node(e.from).name : "AB"[p]; });
  const keys = el("div", { className: "keys" }, key("var(--c1)", "A : " + both[0]), key("var(--c2)", "B : " + both[1]));
  if (d.kind === "joint") {
    const key = (color, text) => el("div", { className: "key" }, swatch({ color }), el("span", {}, text));
    return [stats(stat("Corrélation", fmt(+d.pearson.toFixed(3) + 0)), stat("Des rangs", fmt(+d.spearman.toFixed(3) + 0)), stat("Y expliqué par X", pct(d.explained[0]))), say(linkText(d)),
      el("h2", {}, "Y selon X"), chart, el("div", { className: "keys" }, key("var(--c1)", d.cells ? "couples possibles" : "tirages"), key("var(--c2)", "Y moyen selon X")),
      ...(d.cells ? [say("Plus la bulle est grande, plus le couple est probable.")] : []),
      say(`Corrélation : proche de 1 ou −1 si les points suivent une droite. Des rangs : la même chose pour une courbe qui monte ou descend toujours. Dans l'autre sens, Y explique ${pct(d.explained[1])} des variations de X.`),
      say(r.exact ? "Mesures exactes ; le nuage est un tirage." : `Simulé, erreur type ${fmt(d.stderr, 2)}.`)];
  }
  if (d.complex && ["distance", "roc", "likelihood"].includes(d.kind)) return inspectPlane(n, r, stat, stats, say, chart, keys);
  if (d.complex) out.push(say(d.kind === "qq" ? `Entrées complexes : on compare les ${PARTS[d.part]}.` : d.test === "means" ? "Entrées complexes : test de Hotelling, l'équivalent de Student pour des moyennes dans le plan." : "Entrées complexes : le test porte sur les modules."));
  if (d.kind === "distance") {
    out.push(stats(stat(MEASURES[d.measure], fmt(d.value)), ...(d.measure === "ks" ? [stat("Atteint en x =", d.value < 1e-9 ? "—" : fmt(d.at))] : [stat("Calcul", r.exact ? "exact" : "simulé")])), say(SENSE[d.measure]));
    if (d.measure === "ks") out.push(say(`${d.before ? "Juste avant ce point" : "Là"}, P(A ≤ x) = ${prob(d.fa)} et P(B ≤ x) = ${prob(d.fb)}.`));
    if (chart) out.push(el("h2", {}, ["ks", "w1"].includes(d.measure) ? "Cumuls de A et de B" : "Distributions de A et de B"), chart, keys);
    if (!r.exact && d.floor > 0) out.push(say(d.value < 2 * d.floor ? `Écart trop petit pour cette simulation : deux lois identiques donneraient déjà environ ${fmt(d.floor, 2)}.` : `Le hasard de la simulation compte pour environ ${fmt(d.floor, 2)}.`));
  } else if (d.kind === "roc") {
    const b = d.best;
    out.push(stats(stat("Aire", fmt(d.value)), stat("Meilleur seuil", fmt(b.s)), stat("Erreurs", pct(d.error))),
      say(`Un tirage de B dépasse un tirage de A dans ${pct(d.value)} des cas (une égalité compte pour moitié).` + (d.value < .5 - 1e-9 ? " En dessous de 0,5, c'est A qui donne les plus grandes valeurs." : "")),
      say(b.right - b.wrong < 1e-9 && b.wrong - b.right < 1e-9 ? "Les deux lois sont identiques : aucune règle ne fait mieux que le hasard." : `Meilleure règle : c'est B si la valeur ${b.above ? "dépasse" : "ne dépasse pas"} ${fmt(b.s)}. Elle reconnaît B dans ${pct(b.right)} des cas, et se trompe sur A dans ${pct(b.wrong)} des cas. « Erreurs » suppose A et B aussi fréquents.`),
      el("h2", {}, "Courbe ROC"), chart, say("Chaque point est un seuil s. La diagonale : A et B impossibles à distinguer."));
  } else if (d.kind === "qq") {
    out.push(stats(stat("Corrélation", fmt(d.value)), stat("Pente", fmt(d.slope)), stat("Décalage", fmt(d.shift))),
      say("Corrélation de 1 : les deux lois ont la même forme, et B se comporte comme pente × A + décalage (la pente est le rapport des écarts-types). Lois identiques : pente 1, décalage 0."),
      el("h2", {}, "Quantiles de B selon ceux de A"), chart, say("Sur la diagonale, A et B ont le même quantile. Des points qui s'en écartent aux deux bouts : ce sont les queues qui diffèrent."));
  } else if (d.kind === "likelihood") {
    out.push(stats(stat("P(A | x)", pct(d.value)), stat("Rapport A / B", d.ratio === null ? "∞" : fmt(d.ratio)), stat("Erreur minimale", pct(d.error))),
      say(d.value === .5 ? "Cette valeur ne permet pas de trancher." : `x = ${fmt(d.at)} vient plutôt de ${d.value > .5 ? "A" : "B"} : ${both[+(d.value < .5)]}.`),
      ...(d.mixed ? [say("Attention : une des lois est continue, l'autre discrète. Une valeur exacte n'a aucune chance de sortir d'une loi continue : dès que x est une valeur possible de la loi discrète, elle l'emporte toujours. Compare plutôt deux lois de même nature.")] : []),
      say("Rapport : combien de fois x est plus probable avec A qu'avec B. Erreur minimale : la part de valeurs mal attribuées, même avec la meilleure règle."),
      el("h2", {}, "Probabilité de A selon x"), chart, keys, say("Le fond montre laquelle des deux l'emporte."));
  } else {
    out.push(stats(stat("Puissance", pct(d.value)), stat("Mesures", fmt(d.n)), stat(`Pour ${pct(d.goal)}`, d.need === null ? "—" : (r.exact ? "" : "≈ ") + fmt(d.need))),
      say(`Avec ${fmt(d.n)} mesures de A et autant de B, le test voit une différence ${pct(d.value)} du temps. Si A et B étaient identiques, il se tromperait au plus ${pct(d.alpha)} du temps environ.`),
      say(d.need === null ? `Puissance de ${pct(d.goal)} jamais atteinte, même avec ${r.exact ? "10 millions" : "2 000"} de mesures de chaque : ce test ne voit pas de différence assez nette.`.replace("2 000 de", "2 000") : `Il faut ${r.exact ? "" : "environ "}${fmt(d.need)} mesures de chaque pour atteindre ${pct(d.goal)}.`));
    if (d.test === "means") out.push(say("Ce test ne regarde que les moyennes. Pour des lois de même moyenne mais de forme différente, prends « cumuls »."));
    out.push(el("h2", {}, "Puissance selon le nombre de mesures"), chart);
  }
  return [...out, say(r.exact ? "Calcul exact." : d.runs ? `Simulé : ${fmt(d.runs)} répétitions du test, erreur type ${pct(d.stderr)}.` : "Simulé.")];
}
// Pd en fonction de Pfa, axe horizontal logarithmique.
function rocChart(d, small = false) {
  const [W, H, L, R, T, B] = small ? [194, 52, 2, 2, 3, 1] : [348, 220, 46, 12, 10, 36];
  const { x, y } = d.roc, lo = Math.log10(x[0]), X = v => L + (Math.log10(v) - lo) / -lo * (W - L - R), Y = v => H - B - v * (H - T - B);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, ...(small ? { "aria-hidden": "true" } : { class: "chart", role: "img", "aria-label": "Probabilité de détection selon la probabilité de fausse alarme" }) });
  if (!small) {
    for (const t of [0, .25, .5, .75, 1]) s.append(svg("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), class: "gridline" }), svg("text", { x: L - 6, y: Y(t) + 4, "text-anchor": "end" }, fmt(t)));
    const every = Math.ceil(-lo / 6);
    for (let p = 0; p >= lo - 1e-9; p -= every) { const t = svg("text", { x: X(10 ** p), y: H - 20, "text-anchor": "middle" }, p ? "10" : "1"); if (p) t.append(svg("tspan", { dy: -4, "font-size": 8 }, "−" + -p)); s.append(t); }
    s.append(svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, "Fausse alarme Pfa"));
  }
  const at = Math.min(1, Math.max(x[0], d.target));
  s.append(svg("path", { class: "line", d: path(x.map((v, i) => [X(v), Y(y[i])])) }), svg("circle", { cx: X(at), cy: Y(d.pd), r: small ? 3 : 5, class: "mid" }));
  if (small) return s;
  const cross = svg("line", { y1: T, y2: H - B, class: "cross", visibility: "hidden" }); s.append(cross);
  s.addEventListener("pointermove", e => {
    const b = s.getBoundingClientRect(), px = (e.clientX - b.x) * W / b.width;
    let i = 0; x.forEach((v, j) => { if (Math.abs(X(v) - px) < Math.abs(X(x[i]) - px)) i = j; });
    cross.setAttribute("x1", X(x[i])); cross.setAttribute("x2", X(x[i])); cross.setAttribute("visibility", "visible");
    tipAt(e, "Pd " + prob(y[i]), "pour Pfa " + prob(x[i]));
  });
  s.addEventListener("pointerleave", () => { $("#tip").hidden = true; cross.setAttribute("visibility", "hidden"); });
  return s;
}

// --- panneau de détail -------------------------------------------------------
// 𝔼 (ou Pd) selon une variable, avec la solution trouvée.
function solutionChart(q, label) {
  const [W, H, L, R, T, B] = [348, 200, 46, 12, 10, 36], pts = q.result.points, xs = pts.map(p => p[0]), ys = [...pts.map(p => p[1]), q.goal];
  const x0 = xs[0], x1 = xs.at(-1), prob01 = Math.min(...ys) >= 0 && Math.max(...ys) <= 1 && Math.max(...ys) > .3, y0 = prob01 ? 0 : Math.min(...ys), y1 = prob01 ? 1 : Math.max(...ys);
  const X = v => L + (v - x0) / (x1 - x0) * (W - L - R), Y = v => H - B - (v - y0) / (y1 - y0 || 1) * (H - T - B);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": `${label} selon ${q.variable}` });
  for (const t of ticks(y0, y1, 4)) s.append(svg("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), class: "gridline" }), svg("text", { x: L - 6, y: Y(t) + 4, "text-anchor": "end" }, fmt(t)));
  for (const t of ticks(x0, x1, 5)) s.append(svg("text", { x: X(t), y: H - 20, "text-anchor": "middle" }, fmt(t)));
  const cross = svg("line", { y1: T, y2: H - B, class: "cross", visibility: "hidden" });
  s.append(svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, q.variable), svg("path", { class: "line", d: path(pts.map(([x, y]) => [X(x), Y(y)])) }), svg("circle", { cx: X(q.result.value), cy: Y(q.result.mean), r: 5, class: "mid" }), cross);
  s.addEventListener("pointermove", e => {
    const b = s.getBoundingClientRect(), px = (e.clientX - b.x) * W / b.width, p = pts.reduce((a, c) => Math.abs(X(c[0]) - px) < Math.abs(X(a[0]) - px) ? c : a);
    cross.setAttribute("x1", X(p[0])); cross.setAttribute("x2", X(p[0])); cross.setAttribute("visibility", "visible");
    tipAt(e, `${label} = ${fmt(p[1])}`, `pour ${q.variable} = ${fmt(p[0])}`);
  });
  s.addEventListener("pointerleave", () => { $("#tip").hidden = true; cross.setAttribute("visibility", "hidden"); });
  return s;
}
const stepList = list => el("div", { className: "steps" }, ...list.flatMap(s => [el("h3", {}, s.title), ...(s.text ? [el("p", {}, s.text)] : []),
  ...(s.lines.length ? [el("div", { className: "formulas" }, ...s.lines.map(f => math(f)))] : [])]));
// Le calcul développé par SymPy, étape par étape.
function developing(n, r) {
  const at = JSON.stringify([keyOf(n.id), graph.nodes.map(m => [m.id, m.type, m.params]), graph.edges, graph.variables, root.custom]);      // déplacer un bloc n'efface rien
  if (steps.node !== n.id || steps.at !== at) steps = { node: n.id, at };
  const q = steps, out = [];
  if (r.learn && !tried.has(ruleOf(r))) {
    const find = el("button", { disabled: learning }, learning ? "Recherche de la formule…" : "Chercher la formule exacte");
    find.onclick = () => learn(n.id);
    out.push(el("p", {}, r.exact ? "La loi est calculée par une intégrale. SymPy peut chercher sa densité écrite sans intégrale : elle sera vérifiée, puis réutilisée." : "Le moteur ne connaît pas encore ce calcul. SymPy peut chercher sa formule : elle sera vérifiée, puis réutilisée."), find);
  }
  out.push(el("h2", {}, "Développement"));
  if (q.result) {
    out.push(stepList(q.result.steps), el("p", {}, q.result.check));
    return out;
  }
  if (added) out.unshift(el("p", {}, `${added > 1 ? added + " nouvelles règles ajoutées" : "Nouvelle règle ajoutée"} dans src/distgraph/regles.json. Fais un commit et un push sur main pour ${added > 1 ? "les" : "la"} retrouver sur le site.`));
  const go = el("button", { disabled: !!q.busy }, q.busy ? "SymPy développe le calcul…" : "Développer le calcul");
  go.onclick = async () => {
    q.busy = true; q.error = ""; inspect();
    try { q.result = await post("/api/derive", { graph: payload(), node: keyOf(n.id) }); } catch (e) { q.error = e.message; }
    q.busy = false;
    if (steps === q) inspect();
  };
  out.push(go);
  if (q.error) out.push(el("p", {}, q.error));
  return out;
}
function table(head, rows) {
  return el("table", {}, el("thead", {}, el("tr", {}, ...head.map(h => el("th", {}, h)))),
    el("tbody", {}, ...rows.map(r => el("tr", {}, ...r.map(c => el("td", {}, c))))));
}
const slug = t => t.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[^\w-]+/g, "-").replace(/^-|-$/g, "").toLowerCase() || "image";
async function shoot(make, name) {
  try { await photo.give(await make(), slug(name) + ".png", small.matches); }
  catch (e) { console.error(e); status("Ce navigateur n'a pas pu fabriquer l'image.", true); }
}
/** Un graphique du panneau, avec son titre et sa légende. */
function shootChart(chart, name) {
  let h = chart.previousElementSibling; while (h && h.tagName !== "H2") h = h.previousElementSibling;
  const n = node(selected), keys = chart.nextElementSibling?.matches(".keys") ? chart.nextElementSibling : null, w = chart.clientWidth, box = el("div", { id: "inspector" });
  const title = el("h1", {}, n.name), sub = h ? el("h2", {}, h.textContent) : "", copy = photo.twin(chart), legend = keys ? photo.twin(keys) : "";
  copy.style.width = w + "px"; copy.style.height = chart.clientHeight + "px";
  for (const e of copy.querySelectorAll(".cross")) e.remove();
  legend && legend.querySelectorAll("input").forEach(i => i.checked || i.closest(".key")?.remove());
  legend && legend.querySelectorAll("input, .parts").forEach(i => i.remove());
  Object.assign(box.style, { position: "absolute", left: "-9999px", top: 0, display: "block", width: w + 32 + "px", height: "auto", maxHeight: "none", padding: "14px 16px", border: 0, transform: "none", overflow: "visible", background: "var(--surface)" });
  box.append(title, sub, copy, legend);
  document.body.append(box);              // le temps de mesurer sa hauteur
  const height = box.offsetHeight; box.remove(); box.style.left = 0;
  return shoot(() => photo.draw(box, w + 32, height, 3), `${n.name}${h ? " " + h.textContent : ""}`);
}
/** Tout le projet, même ce qui dépasse de l'écran. */
function snapshotAll() {
  const boxes = [...layer.querySelectorAll(".node")];
  if (!boxes.length) return status("Le projet est vide : rien à photographier.", true);
  const x0 = Math.min(...boxes.map(b => b.offsetLeft)), y0 = Math.min(...boxes.map(b => b.offsetTop)), m = 30;
  const w = Math.max(560, Math.max(...boxes.map(b => b.offsetLeft + b.offsetWidth)) - x0 + 2 * m), h = Math.max(...boxes.map(b => b.offsetTop + b.offsetHeight)) - y0 + 2 * m + 30;
  const before = view, chosenOne = selected;
  view = { x: m - x0, y: m - y0, k: 1 }; applyView();         // les fils se placent d'après l'écran
  layer.querySelectorAll(".selected").forEach(b => b.classList.remove("selected"));
  const box = photo.twin(canvas);
  view = before; applyView();
  layer.querySelector(`[data-id="${chosenOne}"]`)?.classList.add("selected");
  box.querySelector("#over")?.remove(); box.querySelector("#empty")?.remove();
  box.querySelectorAll("[hidden], .wire-hit, .remove").forEach(e => e.remove());
  Object.assign(box.style, { width: w + "px", height: h + "px", flex: "none" });
  return shoot(() => photo.draw(box, w, h, Math.min(2, 8000 / Math.max(w, h))), root.name ?? $("#file").textContent.replace(/\.json$/, ""));
}
/** Ce que la conversion coûte au signal (adc.py). */
function converted(d) {
  const stat = (l, v) => el("div", {}, el("span", {}, l), el("b", {}, v)), db = v => v === null ? "—" : fmt(v, 3) + " dB";
  const out = [el("div", { className: "stats" }, stat("Saturé", pct(d.clipped)), stat("Erreur efficace", d.error === null ? "—" : fmt(d.error, 3)), stat("Signal / erreur", db(d.ratio)))];
  if (d.complex) out.push(el("p", {}, "Chaque partie, réelle et imaginaire, passe dans son propre convertisseur. « Saturé » : en moyenne sur les deux."));
  if (d.step) out.push(el("p", {}, `${(2 ** d.bits).toLocaleString("fr-FR")} niveaux, séparés de ${fmt(d.step, 3)}.`));
  if (d.scales) {
    const [x, y] = d.scales, near = d.full >= x[0] && d.full <= x.at(-1);
    out.push(el("h2", {}, "Bien choisir la pleine échelle"), curveChart({ x, y, log: true, at: near ? d.full : undefined, label: "Rapport signal sur erreur selon la pleine échelle", xlab: "Pleine échelle A (en hauteur : signal / erreur, en dB)", ticksX: true, say: i => [db(y[i]), `A = ${fmt(x[i], 3)}`] }, false),
      el("p", {}, `Trop petite, elle sature ; trop grande, elle arrondit grossièrement. Avec ${d.bits} bit${d.bits > 1 ? "s" : ""}, le mieux est vers A = ${fmt(d.best, 2)}.`));
  }
  return out;
}
function inspect() {
  detail();
  explain($("#inspector"));
  for (const chart of $("#inspector").querySelectorAll("svg.chart"))
    (chart.nextElementSibling?.matches(".keys") ? chart.nextElementSibling : chart).after(button("Enregistrer l'image", () => shootChart(chart), { className: "shoot" }));
  fitFormulas();
}
/** Une formule un peu trop longue pour le panneau est réduite ; au-delà, elle défile. */
function fitFormulas() {
  for (const m of $("#inspector").querySelectorAll(".formulas math")) {
    m.style.fontSize = "";
    const k = m.clientWidth / m.scrollWidth;
    if (k < 1) m.style.fontSize = `${Math.max(10.5, Math.floor(150 * k) / 10)}px`;
  }
}
new ResizeObserver(fitFormulas).observe($("#inspector"));
// --- Apprendre : fiches des lois, guide et lexique, dans une même fenêtre --------------------
let trail = [];
/** Ouvre une page ; « Retour » rend la précédente. */
function teach(page) {
  const box = $("#learn");
  if (!box.open) { trail = []; box.showModal(); }
  trail.push(page); turn();
}
function turn() {
  $("#learn .body").replaceChildren(...trail.at(-1)());
  $("#learn .body").scrollTop = 0;
  $("#learn-back").hidden = trail.length < 2;
}
$("#learn-back").onclick = () => { trail.pop(); turn(); };
const cards = list => el("div", { className: "cards" }, ...list.map(([name, text, run]) => { const b = button("", run); b.append(el("b", {}, name), el("span", {}, text)); return b; }));
function term(id) {
  const t = L.TERMS[id], pic = el("div", { className: "pic" });
  pic.innerHTML = t.pic;                  // dessin écrit dans learn.js
  return [el("h2", {}, t.name), pic, el("p", {}, t.say), el("p", {}, button("Tout le lexique", () => teach(lexicon)))];
}
/** Usages par métier (usages.py) : une question, un projet prêt à ouvrir, ce qui manque encore. */
const trades = () => [el("h2", {}, "Usages par métier"), el("p", {}, "Choisis un domaine : tu y trouves une question typique et un projet prêt à ouvrir, que tu peux ensuite adapter."),
  cards(project.trades.map(t => [t.name, t.ask, () => teach(() => trade(t))]))];
function trade(t) {
  const all = [...project.projects, ...project.examples], list = items => el("ul", {}, ...items.map(x => el("li", {}, x)));
  return [el("h2", {}, t.name), el("p", { className: "ask-big" }, t.ask), el("h3", {}, "Projets à ouvrir"),
    cards(t.projects.map(id => all.find(e => e.id === id)).map(e => [e.title, e.text, () => { $("#learn").close(); openExample(e); if (small.matches) sheet(""); }])),
    el("h3", {}, "Ce que tu peux faire"), list(t.do), ...(t.soon.length ? [el("h3", {}, "Pas encore possible, prévu"), list(t.soon)] : []),
    el("p", {}, "Les chiffres de ces projets sont inventés pour l'exemple : remplace-les par les tiens.")];
}
const lexicon = () => [el("h2", {}, "Lexique"), el("p", {}, "Dans le panneau de détail, les mots soulignés en pointillés ouvrent la même explication."),
  ...Object.entries(L.CHAPTERS).flatMap(([chapter, ids]) => [el("h3", {}, chapter),
    cards(ids.map(id => [L.TERMS[id].name, L.TERMS[id].say.split(/(?<=[.:?]) /)[0].replace(/ :$/, "."), () => teach(() => term(id))]))])];
const sheets = () => [el("h2", {}, "Fiches des lois"), ...[...new Set(Object.keys(L.LAWS).map(t => blocks[t].law))].flatMap(g => [el("h3", {}, g), cards(Object.keys(L.LAWS).filter(t => blocks[t].law === g).map(t => [blocks[t].label, L.LAWS[t].life, () => teach(() => lawSheet(t))]))])];
function lawSheet(type) {
  const b = blocks[type], s = L.LAWS[type], labels = p => p.label === "dim" ? "Nombre de mesures" : p.label;
  const out = [el("h2", {}, `Loi : ${b.label}`), el("p", {}, el("b", {}, "Dans la vie courante. "), s.life), el("h3", {}, "Ce que change chaque réglage")];
  const plots = [];
  for (const p of b.params.filter(p => s.set[p.name])) {
    const [say, ...values] = s.set[p.name], hole = el("div", { className: "effect" }, el("p", {}, el("b", {}, labels(p) + ". "), say));
    if (values.length) { const wait = el("p", { className: "wait" }, "Calcul des courbes…"); hole.append(wait); plots.push({ p, values, hole, wait }); }
    out.push(hole);
  }
  if (plots.length) effects(type, plots);
  return [...out, el("h3", {}, "Lois voisines"), cards(Object.entries(s.near).map(([t, why]) => [blocks[t].label, why, () => teach(() => lawSheet(t))])), el("h3", {}, "L'essayer"), placer(type)];
}
/** Les courbes d'une fiche : la vraie loi, calculée pour trois valeurs de chaque réglage. */
async function effects(type, plots) {
  const nodes = plots.flatMap(({ p, values }) => values.map((v, i) => ({ id: `${p.name}-${i}`, type, name: "x", x: 0, y: 0, params: { ...defaults(blocks[type]), [p.name]: v } })));
  try {
    const r = await post("/api/evaluate", { graph: { variables: [], nodes, edges: [] }, draft: true });
    for (const { p, values, hole, wait } of plots) {
      const list = values.map((v, i) => ({ name: `${p.label} = ${fmt(v)}`, color: `var(--c${i + 1})`, r: r.results[`${p.name}-${i}`], why: "", cut: null, edge: {}, off: false, radius: null }));
      wait.replaceWith(blocks[type].law === "Complexes" ? scopePlane(list, false) : scopeChart(list, "y", false), el("div", { className: "keys" }, ...list.map(t => el("span", { className: "key" }, swatch(t), el("span", {}, t.name)))));
    }
  } catch (e) { for (const { wait } of plots) wait.textContent = "Les courbes n'ont pas pu être calculées : " + e.message; }
}
/** Régler une loi avant de la poser sur le graphe. */
function placer(type) {
  const b = blocks[type], params = defaults(b), rows = b.params.filter(p => p.label !== "dim" && L.LAWS[type].set[p.name] && ["float", "int", "text"].includes(p.kind) && p.name !== "table" && type !== "vector").map(p => {
    const i = el("input", { type: "text", inputMode: "decimal", value: p.default, spellcheck: false });
    i.oninput = () => { params[p.name] = i.value.trim() === "" ? p.default : i.value.trim().replace(",", "."); };
    return el("label", {}, el("span", {}, p.label), i);
  });
  return el("div", { className: "placer" }, ...rows, button("Poser sur le graphe", () => {
    $("#learn").close();
    insert(type, b.label, params, ...freeSpot(b));
    showNew();
  }, { className: "main" }));
}
function guide(step) {
  const { q, a } = L.ASK[step];
  return [el("h2", {}, step === "start" ? "Quelle loi choisir ?" : q), ...(step === "start" ? [el("p", {}, q)] : []), cards(a.map(([name, text, to]) => [name, text, () => teach(typeof to === "string" ? () => guide(to) : () => advice(to))]))];
}
const advice = ([best, ...others]) => [el("h2", {}, `Prends la loi : ${blocks[best].label}`), el("p", {}, el("b", {}, "Par exemple. "), L.LAWS[best].life), placer(best), el("p", {}, button("Voir sa fiche", () => teach(() => lawSheet(best)))),
  ...(others.length ? [el("h3", {}, "Ou encore"), cards(others.map(t => [blocks[t].label, L.LAWS[t].life, () => teach(() => lawSheet(t))]))] : [])];
/** Dans le panneau, chaque mot du lexique s'explique d'un toucher. */
function explain(box) {
  for (const e of box.querySelectorAll("h2, th, td:first-child, .stats span, .way")) {
    const id = Object.hasOwn(L.BY_WORD, e.textContent) && L.BY_WORD[e.textContent];
    if (id && !e.querySelector("button")) e.replaceChildren(button(e.textContent, () => teach(() => term(id)), { className: "term" }));
  }
}
function detail() {
  const box = $("#inspector"), n = node(selected), r = n && results[keyOf(selected)];
  const focused = document.activeElement?.id === "ask", open = box.querySelector("details")?.open;
  $("#tip").hidden = true;
  box.classList.remove("stale");
  const scroll = box.dataset.of === selected ? box.scrollTop : 0;
  box.dataset.of = selected ?? "";
  if (!n) return box.replaceChildren(el("p", {}, "Sélectionne un bloc pour voir sa distribution en détail."));
  const b = blocks[n.type];
  box.classList.toggle("t-complex", !!r?.complex);
  const io = (l, items) => items.length ? el("tr", {}, el("th", {}, l), el("td", {}, items.join(", "))) : "";
  const flows = b.panel ? [] : b.inputs.map((inp, i) => {
    const src = graph.edges.filter(e => e.to === n.id && e.port === i).map(e => node(e.from).name + (e.out ? ` ${blocks[node(e.from).type].outputs[e.out]}` : "") + (typeOf(source(e)) ? ` (${typeName(source(e))})` : ""));
    return inp.name + " ← " + (src.join(", ") || (b.fallback[i] ? String(n.params[b.fallback[i]] ?? 0) : "rien de branché"));
  });
  const take = button("Copier", () => copy([n.id]), { title: "Ctrl+C ; à coller ici ou dans un autre onglet" }), twin = el("button", { title: "Ctrl+C puis Ctrl+V" }, "Dupliquer"), drop = el("button", { title: "Suppr" }, "Supprimer");
  twin.onclick = () => { copy([n.id]); paste(); if (small.matches) { sheet(""); zoomTo(selected); } };
  drop.onclick = () => { remove(n.id); sheet(""); };
  const parts = [el("h1", {}, n.name, ...(r && !r.error && !b.panel ? [" ", way(r)] : [])), el("div", { className: "actions" }, take, twin, drop), el("p", {}, (b.law ? "Loi : " + b.label : b.label) + ". " + b.help),
    el("table", { className: "io" }, io(flows.length > 1 ? "Entrées" : "Entrée", flows), b.outputs?.length > 1 ? io("Sorties", b.outputs) : io("Sortie", [b.output + (typeOf(r) ? " : " + typeName(r) : "")]))];
  if (b.panel) return box.replaceChildren(parts[0], parts[1], el("p", {}, b.help), ...(n.type === "scope" ? inspectScope(n) : n.type === "curve" ? inspectCurve(n) : n.type === "map" ? inspectMap(n) : n.type === "profile" ? inspectProfile(n) : []));
  if (b.made) parts.splice(2, 0, el("div", { className: "actions" }, button(`${PUZZLE} ${b.made === "blocks" ? "Le construire avec des blocs de base" : "Comment il calcule"}`, () => { if (small.matches) sheet(""); showMade(n); })));
  if (b.custom) parts.splice(2, 0, el("div", { className: "actions" }, button("Voir et modifier l'intérieur", () => enter(n.type)), keeper(n.type)));
  if (b.law) parts.splice(3, 0, el("p", {}, el("b", {}, "Dans la vie courante. "), L.LAWS[n.type].life, " ", button("Fiche de la loi", () => teach(() => lawSheet(n.type)), { className: "term" })));
  if (b.outputs?.length > 1) parts.push(el("div", { className: "modes" }, ...b.outputs.map((label, k) => {
    const x = button(label, () => { shown[n.id] = k; showResult(n); inspect(); });
    x.setAttribute("aria-pressed", keyOf(n.id) === outKey(n.id, k));
    return x;
  })));
  const formulas = r?.marginal?.length ? [el("h2", {}, "Formule exacte de chaque élément, pris seul"), el("div", { className: "formulas" }, ...r.marginal.map(f => math(f))),
    el("p", {}, "La loi jointe de tous les éléments, elle, est simulée.")]
    : r?.formula?.length ? [el("h2", {}, r.numeric ? "Ce qui est calculé" : "Formule exacte"), el("div", { className: "formulas" }, ...r.formula.map(f => math(f)))]
    : r && !r.error && !r.raw ? [el("p", {}, "Pas de formule exacte ici : résultat simulé.")] : [];
  if (r?.expectation && !r.detection) formulas.push(el("h2", {}, r.marginal?.length || r.iid ? "𝔼 de chaque élément" : "𝔼"), el("div", { className: "formulas" }, math(r.expectation)));
  if (r?.glossary?.length) formulas.push(el("h2", {}, "Les fonctions de ces formules"), ...r.glossary.map(g => el("div", { className: "meaning" },
    el("p", {}, el("b", {}, math(g.name, false)), " : ", g.text), ...(g.tex.length ? [el("div", { className: "formulas" }, ...g.tex.map(t => math(t)))] : []))));
  if (r?.method) formulas.push(el("h2", {}, "Comment c'est calculé"), stepList(r.method));
  if (r?.unrelated) parts.push(el("p", { className: "error" }, UNRELATED + " Un copier-coller de X, ou une « Copie indépendante », est un autre tirage : branche la condition sur X lui-même."));
  if (r?.given > 0) formulas.push(el("p", {}, `La condition est vraie dans ${pct(r.given)} des cas. La sortie est un nouveau tirage, indépendant de X.`));
  if (r?.literal) {
    formulas[0].textContent = "Formule avec les valeurs actuelles";
    formulas.unshift(el("h2", {}, "Formule avec tes variables"),
      el("div", { className: "formulas" }, ...r.literal.lines.map(f => math(f)), ...(!r.expected?.tex && r.literal.expectation ? [math(r.literal.expectation)] : [])));
  }
  if (r?.expected && !r.detection) formulas.unshift(el("h2", {}, (r.vector ? "𝔼 de chaque élément" : "𝔼") + " en fonction de tes variables"), r.expected.tex
    ? el("div", { className: "formulas" }, math("E[X] = " + r.expected.tex), ...(r.expected.note ? [math(r.expected.note)] : []), el("p", {}, "Avec les valeurs actuelles : ", el("b", {}, mean({ ...r, mean: r.expected.value })), r.exact ? "" : ". Cette formule est exacte, même si le reste du bloc est simulé."))
    : el("p", {}, "Pas de formule simple avec tes variables ici : seule la valeur est connue."));
  if (r?.spread && !r.detection) {
    const rows = [["std", "Écart-type", "\\sigma = "], ["var", "Variance", "\\sigma^{2} = "], ["median", "Médiane", "\\text{médiane} = "]].filter(([k]) => r.spread[k]);
    const at = r.expected ? 2 : 0;          // juste après l'espérance
    formulas.splice(at, 0, ...rows.flatMap(([k, label, sign]) => [el("h2", {}, `${label}${r.vector ? " de chaque élément" : ""} en fonction de tes variables`),
      el("div", { className: "formulas" }, math(sign + r.spread[k].tex), ...(r.spread[k].notes ?? []).map(t => math(t)), el("p", {}, "Avec les valeurs actuelles : ", el("b", {}, k === "var" ? fmt(r.spread[k].value) + squared(r.unit) : withUnit(r.spread[k].value, r.unit))))]),
      ...(r.spread.quantiles ? [el("h2", {}, `Quantiles${r.vector ? " de chaque élément" : ""} en fonction de tes variables`), el("div", { className: "formulas" },
        ...r.spread.quantiles.flatMap((q, i) => q && i !== 2 ? [math(`q_{${[5, 25, 50, 75, 95][i]}\\,\\%} = ${q.tex} \\approx ${fmt(q.value).replace(",", "{,}")}`)] : []),
        ...[...new Set(r.spread.quantiles.flatMap(q => q?.notes ?? []))].map(t => math(t)))] : []));
  }
  if (r && !r.error && !r.vector && !r.complex && !r.versus && r.metric === undefined) formulas.push(...developing(n, r));
  const said = phrase(r, isEvent(n), v => withUnit(v, r.unit)), words = said && el("p", { className: "said" }, said);
  if (r?.report && r.metric === undefined) parts.push(...R.full(r.report));
  if (r?.error) parts.push(el("div", { className: "error" }, r.error));
  else if (r?.metric !== undefined) {
    parts.push(...R.full(r.report), ...S.solving(n, r), el("p", {}, r.exact ? "Calcul exact." : "Résultat estimé par des tirages au hasard."), el("p", {}, `La sortie du bloc est ce nombre : ${b.output}. Branche-le sur une « Courbe » pour le suivre selon une variable.`));
  } else if (r?.vector) {
    const of = r.complex ? "Module de chaque élément" : "Chaque élément";
    parts.push(...formulas, el("h2", {}, of + " : 5 à 95 %, et médiane"), bandChart(r),
      el("h2", {}, r.complex ? "Corrélation entre éléments (module)" : "Corrélation entre éléments"), ...heatmap(r));
    if (!r.exact) parts.push(el("p", {}, `Simulé sur ${r.n.toLocaleString("fr-FR")} tirages ; quantiles et corrélations estimés sur ${r.rows.toLocaleString("fr-FR")}.`));
    parts.push(el("p", {}, "Branche « Statistique d'un vecteur » pour un maximum, un k-ième élément ou un seul de ses éléments."), ...sampling(n),
      el("details", { open: !!open }, el("summary", {}, "Table des éléments"), el("div", { className: "scroll" },
        table(["i", "𝔼", "Écart-type", "5 %", "50 %", "95 %"], r.std.map((s, i) => [i + 1, r.complex ? mean({ complex: true, mean: [r.mean.re[i], r.mean.im[i]] }) : fmt(r.mean.re[i]), fmt(s), ...["lo", "mid", "hi"].map(k => fmt(r.plot[k][i], 3))])))));
  } else if (r?.versus) {
    parts.push(...inspectVersus(n, r), ...formulas, ...S.solving(n, r));
  } else if (r?.detection) {
    const d = r.detection, stat = (l, v) => el("div", {}, el("span", {}, l), el("b", {}, v));
    parts.push(el("div", { className: "stats" }, stat("Détection Pd", prob(d.pd)), stat("Fausse alarme", prob(d.pfa)), stat("Seuil", fmt(d.threshold))), ...S.solving(n, r));
    if (words) parts.push(words);
    if (offTarget(d)) parts.push(el("p", {}, `Fausse alarme demandée : ${prob(d.target)}. Le seuil ne peut pas l'atteindre exactement avec ces valeurs.`));
    if (d.pd < d.pfa * .9) parts.push(el("p", {}, "Attention : H1 donne ici des valeurs plus petites que H0, et le test ne réagit qu'aux grandes. Échange les deux entrées, ou change le signe avec « a·X + b »."));
    parts.push(...formulas, el("h2", {}, "Courbe COR : détection selon la fausse alarme"), rocChart(d),
      el("p", {}, d.h0_exact && d.h1_exact ? "Calcul exact." : `Simulé : ${[!d.h0_exact && "seuil (H0)", !d.h1_exact && "détection (H1)"].filter(Boolean).join(" et ")}.`),
      el("p", {}, "Le test déclare une détection quand la valeur dépasse le seuil. La sortie vaut 1 dans ce cas, avec les valeurs de H1."));
  } else if (r?.complex) {
    const stat = (l, v) => el("div", {}, el("span", {}, l), el("b", {}, v));
    parts.push(el("div", { className: "stats two" }, stat("Moyenne 𝔼", mean(r)), stat("Écart-type √E|z − μ|²", fmt(r.std))), ...(r.adc ? converted(r.adc) : []), ...formulas, cloud(r.plot),
      el("p", {}, `${r.plot.x.length} points tirés. ` + (r.exact ? "𝔼 et écart-type exacts." : `𝔼 et écart-type simulés sur ${r.n.toLocaleString("fr-FR")} tirages.`)),
      el("p", {}, "Pour une courbe, un maximum ou un k-ième élément, ajoute un bloc « Fonction d'une variable f(X) » : module, module carré, partie réelle…"),
      ...sampling(n),
      el("details", { open: !!open }, el("summary", {}, "Table des points"),
        el("div", { className: "scroll" }, table(["Re", "Im", "Module"], r.plot.x.map((x, i) => [fmt(x), fmt(r.plot.y[i]), fmt(Math.hypot(x, r.plot.y[i]))])))));
  } else if (r) {
    const stat = (l, v, e) => el("div", {}, el("span", {}, l), el("b", {}, withUnit(sure(v, e), r.unit)), ...(e > 0 && v != null ? [el("small", {}, "± " + withUnit(e, r.unit, 2))] : []));
    const spread = [stat("Écart-type", r.std, r.std_error), ...(lasting(r) === undefined || isEvent(n) ? [] : [el("div", {}, el("span", {}, "Variance"), el("b", {}, fmt(sure(r.std ** 2, r.std_error && 2 * r.std * r.std_error)) + squared(r.unit)))]), stat("Médiane", r.quantiles[2][1], r.quantile_errors?.[2])], event = isEvent(n);
    if (event) formulas.push(el("p", {}, "Le bloc vaut 1 si l'événement arrive, et 0 sinon. Sa moyenne 𝔼[Y] est donc exactement la probabilité de l'événement."), el("div", { className: "stats" }, stat("𝔼", r.mean, r.stderr), ...spread));
    parts.push(event ? el("div", { className: "stats two" }, el("div", {}, el("span", {}, "Probabilité"), el("b", {}, eventChance(r))), r.exact ? el("div", {}, el("span", {}, "Valeur précise"), el("b", {}, fmt(r.mean, 6))) : el("div", {}, el("span", {}, "Erreur type"), el("b", {}, bound(r) ? "—" : "± " + chance(r.stderr)))) : el("div", { className: "stats" }, ...(r.nature === "point" ? [stat("Valeur", r.mean, r.stderr)] : [stat("Moyenne 𝔼", r.mean, r.stderr), ...spread])), ...(r.unit ? [el("p", {}, `Résultat en ${r.unit}. Les courbes et les autres chiffres sont dans cette unité, sans préfixe.`)] : []), ...(r.adc ? converted(r.adc) : []), ...formulas);
    if (words) parts.splice(formulas.length ? parts.indexOf(formulas[0]) : parts.length, 0, words);
    // La question la plus fréquente, donc tout en haut. Un « oui ou non » n'a pas de seuil.
    if (!event) {
      const ask = el("input", { id: "ask", type: "number", step: "any", value: asked[n.id] ?? "" });
      ask.oninput = () => { asked[n.id] = ask.value; clearTimeout(evalTimer); evalTimer = setTimeout(compute, 200); };
      const top = [el("h2", {}, "Probabilité d'un seuil"), el("label", { className: "ask" }, "Seuil", ask)];
      if (r.query && asked[n.id] !== "") top.push(table(["", "Probabilité"], [["X ≥ " + fmt(r.query.x), chance(r.query.ge)], ["X ≤ " + fmt(r.query.x), chance(r.query.le)], ...(r.nature === "discrete" ? [["X > " + fmt(r.query.x), chance(r.query.gt)], ["X < " + fmt(r.query.x), chance(r.query.lt)]] : [])]));
      parts.splice(formulas.length ? parts.indexOf(formulas[0]) : parts.length, 0, ...top);
    }
    const btn = (m, l) => { const x = el("button", { "aria-pressed": mode === m }, l); x.onclick = () => { mode = m; inspect(); }; return x; };
    parts.push(el("div", { className: "modes" }, btn("y", r.plot.kind === "bars" ? "Probabilités" : "Densité"), btn("cdf", "Cumul")), chart(r.plot));
    if (r.plot.cut) parts.push(el("p", {}, `Hors du dessin : ${pct(r.plot.cut)} des valeurs, très loin du centre.`));
    if (r.plot.atoms?.length) parts.push(el("h2", {}, "Masses ponctuelles, hors courbe"),
      el("div", { className: "scroll" }, table(["x", "P(X = x)"], r.plot.atoms.map(([x, p]) => [fmt(x), pct(p)]))));
    parts.push(el("p", {}, r.numeric ? "Calcul numérique, sans tirage au hasard : les probabilités sont justes à environ 0,002 près. Une probabilité plus petite que cela n'est pas fiable." : r.exact ? "Calcul exact." : `Simulé sur ${r.n.toLocaleString("fr-FR")} tirages${r.even ? ", répartis régulièrement pour réduire l'erreur" : ""}.${r.no_mean ? "" : " « ± » donne l'erreur type de chaque chiffre."}`), warning(r));
    parts.push(el("h2", {}, "Quantiles"), table(r.quantiles.map(([p]) => Math.round(p * 100) + " %"), [r.quantiles.map(([, v], i) => fmt(sure(v, r.quantile_errors?.[i])))]));
    if (n.type !== "threshold" && !b.law) parts.splice(parts.indexOf(formulas[0]), 0, ...S.solving(n, r));
    parts.push(...sampling(n), el("details", { open: !!open }, el("summary", {}, "Table des valeurs"),
      el("div", { className: "scroll" }, table(["x", r.plot.kind === "bars" ? "P(X = x)" : "Densité", "P(X ≤ x)"],
        r.plot.x.map((x, i) => [fmt(x), r.plot.kind === "bars" ? pct(r.plot.y[i]) : fmt(r.plot.y[i], 3), pct(r.plot.cdf[i])])))));
  }
  if (r && !r.error && r.shared && n.type !== "linked" && !r.unrelated && !(n.type === "conditional" && !graph.edges.some(e => e.to === n.id && e.port === 1))) parts.push(el("p", { className: "linked" }, r.shared.length ? `Entrées liées : elles partagent le même tirage de « ${r.shared.join(" », « ")} ». Pour un tirage de plus, pose un autre bloc.` : "Entrées indépendantes : elles n'ont aucun tirage en commun."));
  if (r && !r.error && !r.vector && !r.complex) parts.push(...S.panel(n, r));
  box.replaceChildren(...parts);
  box.scrollTop = scroll;
  if (focused) $("#ask")?.focus();
}

// --- assistant ------------------------------------------------------------------
const talk = [];        // les derniers échanges, pour que « mets plutôt 3 » ait un sens
function assistant() {
  const chat = $("#chat"), log = $("#chat-log"), input = $("#chat-text"), mic = $("#chat-mic"), form = chat.querySelector("form");
  // Lecture à voix haute : seulement avec une voix installée sur l'appareil. Certaines voix de Chrome envoient le texte à Google.
  const speaker = () => window.speechSynthesis?.getVoices().find(v => v.localService && /^fr/i.test(v.lang));
  speaker();                    // la liste se remplit après un premier appel
  let busy = false, ear = null, opened = false;
  const say = (who, text) => { const p = el("p", { className: who }, text); log.append(p); log.scrollTop = log.scrollHeight; return p; };
  const show = open => {
    chat.hidden = !open;
    $("#talk").setAttribute("aria-expanded", open);
    if (open) { sheet(""); if (!opened) { opened = true; prepare(); } } else { ear?.abort(); window.speechSynthesis?.cancel(); }
  };
  $("#talk").onclick = () => show(chat.hidden);
  $("#chat-close").onclick = () => show(false);

  // Premier usage : le modèle est gros, on ne le télécharge que si la personne le demande.
  async function prepare() {
    const why = await llm.obstacle();
    if (why) return say("ai", why);
    const ready = await llm.downloaded().catch(() => null);
    if (ready) return load(ready);
    say("ai", "Je fonctionne directement dans cette page, gratuitement et sans serveur. Il faut d'abord me télécharger, une seule fois. Mieux vaut être en Wi-Fi.");
    offer(small.matches ? llm.MODELS.slice(0, 1) : llm.MODELS);
  }
  function offer(models) {
    const box = el("div", { className: "choices" });
    for (const m of models) {
      const b = el("button", {}, `${m.name} : ${m.size} à télécharger, ${m.memory} de mémoire`);
      b.onclick = () => { box.remove(); load(m); };
      box.append(b);
    }
    log.append(box); log.scrollTop = log.scrollHeight;
  }
  async function load(m) {
    const line = say("ai", "Préparation de l'IA…"), bar = el("progress", { max: 1, value: 0 });
    line.append(bar);
    try {
      await llm.start(m, share => { bar.value = share; line.firstChild.textContent = `Préparation de l'IA : ${Math.round(100 * share)} %`; });
      line.textContent = "Prête. Dis-moi ce que tu veux ajouter, par exemple : « la somme de deux dés, et regarde si elle dépasse 8 ». « Annuler » défait ma dernière action.";
      form.hidden = false; if (!small.matches) input.focus();
    } catch (e) {
      console.error(e);
      line.className = "ai error"; line.textContent = "L'IA n'a pas pu démarrer : connexion coupée, ou pas assez de mémoire sur cet appareil.";
      offer(small.matches ? [m] : llm.MODELS);
    }
  }
  async function ask(text, spoken) {
    if (busy || !(text = text.trim())) return;
    busy = true; form.classList.add("busy"); input.value = "";
    say("me", text);
    const wait = say("ai", "Je réfléchis…");
    try {
      const start = snapshot, offered = Object.fromEntries(Object.entries(blocks).filter(([k, b]) => !b.panel && (inside.length || !["input", "output"].includes(k)))),
        project = () => projectText(plain(), offered, results, selected), run = a => a.actions?.length ? apply(a.actions, graph, offered) : null;
      let answer = await llm.ask(text, project(), offered, plain().nodes, talk.slice(-4)), done;
      try { done = run(answer); } catch (e) {      // une seule nouvelle chance, en expliquant l'erreur
        answer = await llm.ask(`${text}\n(Ta réponse précédente était impossible : ${e.message})`, project(), offered, plain().nodes, talk.slice(-4));
        try { done = run(answer); } catch (e) { throw new Error(`Je n'ai pas réussi, et rien n'a changé. ${e.message}`); }
      }
      if (snapshot !== start) throw new Error("Le projet a changé pendant ma réponse : redis-moi ta demande.");
      if (done) {
        const more = done.graph.nodes.some(n => !node(n.id));
        setGraph(done.graph);
        if (done.last || !node(selected)) selected = done.last;
        changed(); if (more) fit();
      }
      const reply = done?.text ?? answer.reponse ?? "Je n'ai pas compris.";
      wait.textContent = reply;
      talk.push({ role: "user", text: `Demande : ${text}` }, { role: "assistant", text: JSON.stringify(answer) });
      const own = spoken && $("#chat-aloud").checked && speaker();
      if (own) { const u = new SpeechSynthesisUtterance(reply); u.voice = own; u.lang = own.lang; speechSynthesis.cancel(); speechSynthesis.speak(u); }
    } catch (e) { wait.textContent = e.message; wait.className = "ai error"; if (!spoken) input.value = text; if (llm.stopped()) { form.hidden = true; offer(small.matches ? llm.MODELS.slice(0, 1) : llm.MODELS); } }
    busy = false; form.classList.remove("busy"); log.scrollTop = log.scrollHeight;
  }
  form.onsubmit = e => { e.preventDefault(); ask(input.value, false); };

  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) { mic.hidden = true; return; }
  const trouble = { NotAllowedError: "Le micro est refusé : autorise-le dans les réglages du navigateur.", NotFoundError: "Aucun micro trouvé." };
  mic.onclick = async () => {
    if (ear) return ear.stop();
    window.speechSynthesis?.cancel();
    let line = null;
    const label = text => { mic.textContent = text; };
    const me = ear = voice.listen({
      progress: x => { if (x < 1 || line) { line ??= say("ai", ""); line.textContent = `Préparation de la dictée, une seule fois (${voice.SIZE}) : ${Math.round(100 * x)} %`; } },
      start: () => { line?.remove(); label("J'écoute…"); mic.setAttribute("aria-pressed", true); },
      text: t => { input.value = t; },
    });
    label("Un instant…");
    let heard = "", failed = false;
    try { heard = await me.done; } catch (e) {
      console.error(e); failed = true; line?.remove();
      say("ai error", trouble[e.name] ?? "La dictée n'a pas pu démarrer : connexion coupée, ou pas assez de mémoire. Tu peux écrire ta demande.");
    }
    if (ear === me) ear = null;
    label("Parler"); mic.setAttribute("aria-pressed", false);
    if (chat.hidden) return void (input.value = "");
    if (heard) ask(heard, true); else if (!failed) { input.value = ""; say("ai error", "Je n'ai rien entendu."); }
  };
}

// --- blocs composés ---------------------------------------------------------------
const button = (label, run, props = {}) => { const b = el("button", props, label); b.onclick = run; return b; };
const SHELF = "distgraph-blocs";        // la librairie de cette personne, dans son navigateur, commune à tous ses projets
let library = {}, picked = null;
try { library = JSON.parse(localStorage.getItem(SHELF)) ?? {}; for (const p of Object.values(library)) p.custom = normalize({ custom: p.custom }).custom; } catch { /* stockage refusé : librairie vide */ }
function shelve(change) {
  const before = { ...library };
  change();
  try { localStorage.setItem(SHELF, JSON.stringify(library)); } catch { library = before; status("La librairie n'a pas pu être enregistrée dans ce navigateur.", true); }
  render();
}
const kept = id => library[id] && JSON.stringify(library[id].custom) === JSON.stringify(C.bundle(id, root.custom, matrices).custom);
const keep = id => shelve(() => { library[id] = C.bundle(id, root.custom, matrices); });
const keeper = id => button(kept(id) ? "Dans ma librairie" : library[id] ? "Mettre à jour ma librairie" : "Ajouter à ma librairie", () => keep(id), { disabled: !!kept(id) });
function renderMine() {
  const all = { ...Object.fromEntries(Object.entries(library).map(([id, p]) => [id, C.describe(id, p.custom[id])])), ...Object.fromEntries(Object.keys(root.custom).map(id => [id, blocks[id]])) };
  // Un bloc ne peut pas se contenir lui-même.
  const fits = id => !inside.some(p => p in C.closure([{ type: id }], { ...library[id]?.custom, ...root.custom }));
  $("#mine").replaceChildren(folding("Mes blocs", ...Object.entries(all).filter(([id]) => fits(id)).map(([id, b]) => {
    const item = paletteItem(id, b.label, b.help, true);
    if (!library[id]) return item;
    return el("div", { className: "row" }, item, button("×", () => confirm(`Retirer « ${b.label} » de ta librairie ? Les projets qui l'utilisent le gardent.`) && shelve(() => { delete library[id]; }), { className: "remove", "aria-label": `Retirer ${b.label} de la librairie` }));
  }), button("Créer un bloc", () => { if (small.matches) sheet(""); graph.nodes.length ? pick(selected ? [selected] : []) : make([]); })));
  $("#edges").hidden = !inside.length;
  // Bandeau : où l'on est.
  const def = graph, bar = $("#inside");
  bar.hidden = !inside.length;
  if (!inside.length) return;
  const name = el("input", { value: def.label, "aria-label": "Nom du bloc" }), help = el("input", { value: def.help, placeholder: "À quoi il sert", "aria-label": "Description du bloc" });
  name.dataset.key = "inside:name"; help.dataset.key = "inside:help"; help.className = "help";
  name.onchange = () => { def.label = name.value.trim() || def.label; changed(); };
  help.onchange = () => { def.help = help.value.trim(); changed(); };
  bar.replaceChildren(button("‹ Terminer", leave, { className: "main" }), name, help, keeper(inside.at(-1)));
}
function go() { results = {}; S.forget(); asked = {}; shown = {}; pick(null); render(); fit(); schedule(); $("#empty").hidden = graph.nodes.length > 0; }
function enter(id) {
  if (small.matches) sheet("");
  inside.push(id); graph = root.custom[id]; selected = null; go();
}
function leave() {
  const id = inside.pop();
  graph = inside.length ? root.custom[inside.at(-1)] : root;
  selected = graph.nodes.find(n => n.type === id)?.id ?? null; go();
}
// Choisir plusieurs blocs, avec un rectangle ou un par un : les déplacer, les copier, les supprimer ou les réunir.
const joinable = id => !["input", "output", ...Object.keys(PANELS)].includes(node(id).type);
function pick(ids) {
  picked = ids && new Set(ids.filter(node));
  document.body.classList.toggle("picking", !!picked);
  $("#choose").setAttribute("aria-pressed", !!picked);
  showPicked();
}
function toggle(id) { picked.delete(id) || picked.add(id); showPicked(); }
function showPicked() {
  for (const id of picked ?? []) if (!node(id)) picked.delete(id);
  layer.querySelectorAll(".node").forEach(e => e.classList.toggle("picked", !!picked?.has(e.dataset.id)));
  const bar = $("#pick"), n = picked?.size ?? 0, ids = [...picked ?? []].filter(joinable);
  bar.hidden = !picked;
  if (!picked) return;
  bar.replaceChildren(el("span", {}, n ? `${n} bloc${n > 1 ? "s choisis" : " choisi"}` : "Trace un rectangle sur le fond, ou touche les blocs un par un"),
    ...(n ? [button("Réunir en un bloc", () => make(ids), { disabled: !ids.length, className: "main", title: "Un seul bloc qui contient ceux-ci. Les Scopes et les curseurs restent dehors." }),
      button("Copier", () => copy(), { title: "Ctrl+C ; à coller ici ou dans un autre onglet" }), button("Dupliquer", () => { copy(); paste(); }, { title: "Ctrl+C puis Ctrl+V" }), button("Supprimer", () => removeAll([...picked]), { title: "Suppr" })]
      : [button("Partir d'un bloc vide", () => make([]))]), button("Terminer", () => pick(null), { title: "Échap" }));
}
$("#choose").onclick = () => { if (small.matches) sheet(""); pick(picked ? null : []); };
function make(ids) {
  const box = $("#make"), [name, help] = box.querySelectorAll("input:not([type])"), shelf = box.querySelector("[type=checkbox]");
  name.value = "Mon bloc"; help.value = "";
  box.querySelector("p").textContent = ids.length ? "Ce qui entre dans ces blocs devient ses entrées, ce qui en sort devient ses sorties, et tes variables deviennent ses réglages."
    : "Il s'ouvre avec une entrée et une sortie. Pose tes blocs entre les deux ; tu peux ajouter d'autres entrées, sorties et réglages.";
  box.querySelector("form").onsubmit = () => {
    const label = name.value.trim() || "Mon bloc";
    let id;
    if (ids.length) {
      const r = C.group(graph, ids, blocks, results, label, help.value.trim());
      root.custom[id = r.id] = r.definition; setGraph(r.graph); selected = r.node;
    } else {
      root.custom[id = C.newId()] = C.blank(label, help.value.trim());
      register(); const c = canvas.getBoundingClientRect();
      const n = { id: "n" + (1 + Math.max(0, ...graph.nodes.map(n => +n.id.slice(1) || 0))), type: id, name: freeName(label), x: Math.round((c.width / 2 - view.x) / view.k - 124), y: Math.round((c.height / 2 - view.y) / view.k - 90), params: {} };
      while (graph.nodes.some(m => Math.abs(m.x - n.x) < 24 && Math.abs(m.y - n.y) < 24)) { n.x += 32; n.y += 32; }
      graph.nodes.push(n); selected = n.id;
    }
    pick(null); changed();
    if (shelf.checked) keep(id);
    if (!ids.length) enter(id);
  };
  box.querySelector("[type=button]").onclick = () => box.close();
  box.showModal(); name.select();
}

// --- mesures importées --------------------------------------------------------------
function measures() {
  const box = $("#csv"), body = box.querySelector(".body"), file = box.querySelector("[type=file]");
  let text = "", title = "";
  const poser = (type, params, name) => { insert(type, name, { ...defaults(blocks[type]), ...params }, ...freeSpot(blocks[type])); box.close(); showNew(); };
  async function read(column) {
    body.replaceChildren(el("p", {}, "Recherche de la loi…"));
    let r;
    try { r = await post("/api/fit", { text, column }); } catch (e) { return body.replaceChildren(el("p", { className: "error" }, e.message)); }
    const name = r.columns.length > 1 || !r.column.startsWith("Colonne") ? r.column : title, chartBox = el("div");
    const draw = f => { chartBox.replaceChildren(fitChart(r.hist, f?.curve)); body.querySelectorAll(".fit").forEach((e, i) => e.setAttribute("aria-current", r.fits[i] === f)); };
    const cols = el("select", { "aria-label": "Colonne" }, ...r.columns.map(c => el("option", { value: c }, c)));
    cols.value = r.column; cols.onchange = () => read(cols.value);
    const rows = r.fits.map(f => {
      const b = blocks[f.type], says = f.gap <= (r.chance ?? 0) ? "compatible avec tes mesures" : "s'en écarte plus que le hasard";
      const see = button("", () => draw(f), { className: "see" });
      see.append(el("b", {}, b.label), el("span", {}, Object.entries(f.params).map(([k, v]) => `${b.params.find(p => p.name === k).label.toLowerCase()} ${fmt(v)}`).join(", ")), el("small", {}, `Écart maximal ${pct(f.gap)} : ${says}`));
      return el("div", { className: "fit" }, see, button("Ajouter", () => poser(f.type, f.params, name)));
    });
    body.replaceChildren(el("p", {}, ...(r.columns.length > 1 ? ["Colonne ", cols, " : "] : []), `${r.n.toLocaleString("fr-FR")} mesures, moyenne ${fmt(r.mean)}, écart-type ${fmt(r.std)}.` + (r.lost ? ` ${r.lost} case(s) sans nombre ignorée(s).` : "") + (r.late ? ` ${r.late} durées marquées « + » n'étaient pas finies : la vraie moyenne est plus longue, et les lois en tiennent compte.` : "")),
      chartBox, ...rows, ...(r.table ? [button(r.summary ? `Garder les mesures, résumées en ${r.summary.toLocaleString("fr-FR")} valeurs` : "Garder les mesures telles quelles", () => poser("table", { table: r.table }, name))] : []),
      el("p", {}, "L'écart compare le cumul des mesures à celui de la loi. Plusieurs lois peuvent convenir : choisis celle qui a un sens pour toi."));
    draw(r.fits[0]);
  }
  /** Un classeur : les lois qu'il décrit, ou une feuille de mesures. */
  async function book(data, tab) {
    body.replaceChildren(el("p", {}, "Lecture du classeur…"));
    let t;
    try { t = await post("/api/table", { data, sheet: tab }); } catch (e) { return body.replaceChildren(el("p", { className: "error" }, e.message)); }
    const pick = el("select", { "aria-label": "Feuille" }, ...t.sheets.map(k => el("option", { value: k }, k)));
    pick.value = t.sheet; pick.onchange = () => book(data, pick.value);
    const top = t.sheets.length > 1 ? [el("p", {}, "Feuille ", pick)] : [];
    if (!t.laws.length) { text = t.text; await read(); return body.prepend(...top); }
    const all = () => { t.laws.slice(0, 30).forEach((l, k) => insert(l.type, l.name, { ...defaults(blocks[l.type]), ...l.params }, 40 + 300 * (k % 4), 40 + 380 * Math.floor(k / 4))); box.close(); sheet(""); fit(); };
    body.replaceChildren(...top, el("p", {}, `${t.laws.length} loi${t.laws.length > 1 ? "s" : ""} dans cette feuille.`), ...t.laws.slice(0, 30).map(l => el("div", { className: "fit" }, el("div", { className: "see" }, el("b", {}, l.name), el("span", {}, " " + blocks[l.type].label + (l.type === "drawn" ? ", à peu près, d'après ses quantiles" : ""))), button("Ajouter", () => poser(l.type, l.params, l.name)))),
      ...(t.laws.length > 1 ? [button("Tout ajouter", all, { className: "main" })] : []));
  }
  file.onchange = async () => {
    const f = file.files[0]; file.value = "";
    if (!f) return;
    title = f.name.replace(/\.\w+$/, "");
    if (f.size > 2e7) return body.replaceChildren(el("p", { className: "error" }, "Fichier trop gros : au plus 20 Mo."));
    if (/\.xls[xm]$/i.test(f.name)) { const u = new Uint8Array(await f.arrayBuffer()); let t = ""; for (let k = 0; k < u.length; k += 32768) t += String.fromCharCode(...u.subarray(k, k + 32768)); return book(btoa(t)); }
    text = await f.text(); read();
  };
  body.replaceChildren(el("p", {}, "Choisis un fichier avec une mesure par ligne. S'il a plusieurs colonnes, tu choisiras la bonne. Écris 120+ pour une pièce qui marchait encore à 120. Un classeur Excel convient aussi : des mesures, ou un tableau de lois avec les colonnes Nom et Loi. Le fichier reste sur ton appareil."));
  box.showModal();
}
function fitChart(h, curve) {
  const W = 480, H = 210, L = 50, R = 10, T = 10, B = 24, a = h.x[0] - h.width / 2, b = h.x.at(-1) + h.width / 2, top = Math.max(...h.y, ...(curve?.y ?? []).filter(y => y < 3 * Math.max(...h.y))) * 1.05;
  const X = x => L + (x - a) / (b - a) * (W - L - R), Y = y => H - B - Math.min(y / top, 1) * (H - T - B), w = X(a + h.width) - X(a);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "Histogramme des mesures, et courbe de la loi choisie" });
  for (const t of ticks(0, top, 4)) s.append(svg("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), class: "gridline" }), svg("text", { x: L - 6, y: Y(t) + 4, "text-anchor": "end" }, fmt(t, 3)));
  for (const t of ticks(a, b, 6)) s.append(svg("text", { x: X(t), y: H - 7, "text-anchor": "middle" }, fmt(t)));
  h.x.forEach((x, i) => s.append(svg("rect", { x: X(x) - w / 2 + .5, width: Math.max(.5, w - 1), y: Y(h.y[i]), height: H - B - Y(h.y[i]), class: "measure" })));
  if (curve) s.append(svg("path", { class: "line", d: path(curve.x.map((x, i) => [X(x), Y(curve.y[i])])) }));
  return s;
}

// --- partage ------------------------------------------------------------------------
const SITE = "https://hipzs.github.io/distgraph/";
async function share() {
  const url = (web ? location.origin + location.pathname : SITE) + "#p=" + await C.pack(whole(root)), long = url.length > 8000;
  if (url.length > 60000) return status("Ce projet est trop gros pour un lien, sans doute à cause d'une grande matrice. Envoie plutôt son fichier.", true);
  if (small.matches && navigator.share) {
    try { return await navigator.share({ title: "distgraph", url }); } catch (e) { if (e.name === "AbortError") return; }
  }
  const box = $("#share"), field = box.querySelector("input"), copy = box.querySelector("[type=button]");
  field.value = url; copy.textContent = "Copier";
  box.querySelector("p").textContent = (tabs.length > 1 ? `L'onglet « ${tab.name} » est dans ce lien : ` : "Tout le projet est dans ce lien : ") + "la personne qui l'ouvre reçoit une copie, et tes prochaines modifications n'y seront pas." + (long ? ` Il est long (${url.length.toLocaleString("fr-FR")} caractères) : certaines messageries peuvent le couper.` : "");
  copy.onclick = async () => { try { await navigator.clipboard.writeText(url); } catch { field.select(); document.execCommand("copy"); } copy.textContent = "Copié"; };
  box.showModal(); field.select();
}
// Un projet reçu par lien s'ouvre dans son onglet : rien n'est remplacé.
async function receive() {
  if (!location.hash.startsWith("#p=")) return {};
  try {
    const g = await C.unpack(location.hash.slice(3)), next = normalize(C.clean(g, simple()));
    Object.assign(matrices, g.matrices);
    return { got: newTab(freeTab("Projet reçu"), next) };
  } catch { return { broken: "Ce lien est incomplet ou abîmé : demande-le à nouveau." }; }
  finally { history.replaceState(null, "", location.pathname + location.search); }
}
function received(t) {
  $("#look").replaceChildren(el("p", {}, "Projet reçu par un lien, ouvert dans un nouvel onglet. Les autres onglets n'ont pas changé."),
    el("div", { className: "actions" }, button("Ne pas le garder", () => closeTab(t, true))), button("×", () => { $("#look").hidden = true; }, { title: "Le garder", "aria-label": "Fermer ce message", className: "remove" }));
  $("#look").hidden = false;
}

// --- matrice de covariance ------------------------------------------------------
function editMatrix(n) {
  const box = $("#matrix"), grid = box.querySelector(".grid"), size = box.querySelector("#matrix-size input"), err = box.querySelector(".error");
  const flip = s => /[ij]/.test(s) ? conj(s) : s;
  // Conjugué d'une saisie comme 0.5+0.2i : la case symétrique d'une matrice hermitienne.
  const conj = s => { const t = s.replace(/\s/g, ""), k = Math.max(t.lastIndexOf("+"), t.lastIndexOf("-")); return k < 0 ? "-" + t : k === 0 ? (t[0] === "-" ? t.slice(1) : "-" + t.slice(1)) : t.slice(0, k) + (t[k] === "+" ? "-" : "+") + t.slice(k + 1); };
  const commit = cov => { n.params.cov = cov; changed(); draw(); };
  function draw() {
    const cov = n.params.cov, rows = cov.rows;
    err.textContent = "";
    $("#matrix-size").hidden = grid.hidden = !rows; $("#matrix-hand").hidden = !!rows;
    $("#matrix-info").textContent = rows ? "Une case modifiée met à jour sa symétrique (conjuguée si elle est complexe, par exemple 0.5+0.2i)."
      : `Importée de ${cov.name} : ${cov.size} × ${cov.size}, ${cov.complex ? "complexe" : "réelle"}. Elle est enregistrée dans le projet.`;
    if (!rows) return;
    size.value = rows.length;
    grid.style.gridTemplateColumns = `repeat(${rows.length}, 1fr)`;
    grid.replaceChildren(...rows.flatMap((row, i) => row.map((v, j) => {
      const c = el("input", { value: v, "aria-label": `Ligne ${i + 1}, colonne ${j + 1}` });
      c.onchange = () => {
        const next = rows.map(x => [...x]), val = c.value.trim().replace(",", ".") || "0";
        next[i][j] = val; if (i !== j) next[j][i] = flip(val);
        const at = [...grid.children].indexOf(document.activeElement);
        commit({ rows: next }); grid.children[at]?.select();
      };
      return c;
    })));
  }
  size.onchange = () => {
    const k = Math.max(1, Math.min(12, Math.round(+size.value) || 1)), old = n.params.cov.rows;
    commit({ rows: Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => old[i]?.[j] ?? (i === j ? "1" : "0"))) });
  };
  $("#matrix-hand").onclick = () => commit({ rows: [["1", "0"], ["0", "1"]] });
  box.querySelector("[type=file]").onchange = async e => {
    const file = e.target.files[0]; e.target.value = "";
    if (!file) return;
    try {
      const data = await new Promise((ok, no) => { const f = new FileReader(); f.onload = () => ok(f.result.split(",")[1] ?? ""); f.onerror = no; f.readAsDataURL(file); });
      const r = await post("/api/matrix", { name: file.name, data });
      matrices[r.key] = r.matrix;
      if (r.complex) n.params.kind = "complex";
      commit({ ref: r.key, name: file.name, size: r.size, complex: r.complex });
    } catch (x) { err.textContent = x.message; }
  };
  draw(); box.showModal();
}

function normalize(g) {
  const { matrices: _, ...rest } = g, out = { ...rest, nodes: g.nodes ?? [], edges: g.edges ?? [], variables: g.variables ?? [] };
  if (!("label" in g)) out.custom = Object.fromEntries(Object.entries(g.custom ?? {}).map(([k, def]) => [k, normalize({ label: "Bloc", help: "", inputs: [], outputs: [], ...def })]));
  out.nodes.forEach((n, i) => { n.params ??= {}; if (n.type === "vector" && n.params.cov) n.params.corr ??= "matrix"; if (n.type === "component") { n.type = "reduce"; n.params = { agg: "element", k: 2, i: n.params.i ?? 1 }; } n.x ??= 40 + 290 * (i % 4); n.y ??= 40 + 300 * Math.floor(i / 4); });
  out.edges.forEach(e => e.port ??= 0);
  return out;
}

// --- démarrage ---------------------------------------------------------------
$("#share-it").onclick = share;
$("#undo").onclick = () => travel(past, future);
$("#redo").onclick = () => travel(future, past);
$("#fit").onclick = fit;
$("#photo").onclick = snapshotAll;
$("#studies").onclick = () => S.open();
// 🧩 : un bloc de niveau plus élevé. Le toucher montre comment le refaire avec des blocs de base.
/** Le code Python de l'onglet affiché. */
async function showCode() { clearTimeout(evalTimer); await compute(); $("#code pre").textContent = python; $("#copy").textContent = "Copier"; $("#code").showModal(); }
const PUZZLE = "🧩", isMade = b => !!b.made || C.isCustom(b.type);
async function showMade(n) {
  const b = blocks[n.type];
  if (C.isCustom(n.type)) return enter(n.type);
  if (b.made !== "blocks") return teach(() => [el("h2", {}, `${PUZZLE} ${b.label}`), el("p", {}, el("b", {}, "Comment il calcule. "), b.made), el("p", {}, "Il n'existe pas de petit montage de blocs de base qui donne le même résultat.")]);
  try {
    const r = await post("/api/recipe", { graph: payload(), node: n.id });
    openExample({ title: r.title, graph: r.graph, select: r.end, look: r.say + (r.compare === "law" ? " Le Scope superpose les deux : les courbes se confondent." : "") });
  } catch (e) { status(e.message, true); }
}
// Le « ? » d'un bloc : un exemple qui l'utilise, le plus parlant d'abord (le bloc y est mis en avant, le projet est petit).
function helpFor(type) {
  const rank = e => (e.graph.nodes.find(n => n.id === e.select)?.type === type ? 0 : 100) + e.graph.nodes.length;
  return [...project.examples, ...project.projects].filter(e => e.graph?.nodes.some(n => n.type === type)).sort((a, b) => rank(a) - rank(b));
}
const ASIDE = "distgraph-de-cote";      // ancienne façon de garder le projet pendant un exemple : repris en onglet au démarrage
/** Quitte un exemple : son onglet se ferme s'il n'a pas été modifié. */
function backToMine() {
  const t = tab, to = tabs.includes(t.from) ? t.from : tabs.find(o => o !== t && o.from === undefined) ?? tabs.find(o => o !== t);
  if (past.length) switchTo(to); else { switchTo(to); closeTab(t, true); }
}
function showExample(type, k = 0) {
  const all = helpFor(type), e = all[k % all.length];
  openExample(e, all.length > 1 ? [button("Autre exemple", () => showExample(type, k + 1))] : []);
  select(graph.nodes.find(n => n.id === e.select && n.type === type)?.id ?? graph.nodes.find(n => n.type === type).id);
}
/** Un exemple s'ouvre dans son onglet ; un onglet vide, ou un exemple resté intact, est réutilisé. */
/** L'onglet d'un exercice : celui qui existe déjà, ou un nouveau, vide. */
function openExercise(e) {
  if (small.matches) sheet("");
  if (!small.matches) bar.show("Probabilités");          // les blocs à poser sont là ; sur téléphone, le ruban prendrait les boutons du haut
  const open = tabs.find(t => t.exercise === e.id);
  if (open) return open === tab ? X.bar(e.id) : switchTo(open);
  const t = Object.assign(newTab(freeTab(e.title.slice(0, 40))), { exercise: e.id });
  if (blank()) { tabs[tabs.indexOf(tab)] = t; load(t); store(0); } else openTab(t);
}
function openExample(e, more = []) {
  const seen = tab.from !== undefined && !past.length, t = Object.assign(newTab(freeTab(e.title.slice(0, 40), seen ? tab : null), structuredClone(e.graph)), { selected: e.select, from: seen ? tab.from : blank() ? null : tab });
  if (seen || blank()) { tabs[tabs.indexOf(tab)] = t; load(t); store(0); } else openTab(t);
  const back = tabs.length > 1 ? [button("Revenir à mon projet", backToMine, { className: "main" })] : [];
  $("#look").replaceChildren(el("p", {}, el("b", {}, e.title + (/[?!]$/.test(e.title) ? " " : ". ")), e.look),
    el("div", { className: "actions" }, ...back, button("Voir le code Python", showCode), ...more), button("×", () => { $("#look").hidden = true; }, { title: "Rester sur cet exemple", "aria-label": "Fermer l'explication", className: "remove" }));
  $("#look").hidden = false;
  // Sur téléphone, le texte se replie sur deux lignes : le graphe garde l'écran.
  $("#look").className = small.matches ? "short" : "";
  $("#look p").onclick = () => small.matches && $("#look").classList.toggle("short");
  fit();              // le bandeau prend de la place en haut
}
$("#by-trade").onclick = () => { $("#examples").close(); teach(trades); };
$("#example").onclick = () => $("#examples").showModal();
// --- exporter -----------------------------------------------------------------------
const FORMATS = [
  ["csv", "Tableau de chiffres (CSV)", "Moyenne, écart-type, quantiles de chaque bloc. S'ouvre dans un tableur français."],
  ["csv_en", "Tableau pour un programme (CSV)", "Le même, avec des virgules entre les colonnes et des points décimaux."],
  ["python", "Chiffres en Python", "Un dictionnaire prêt à coller dans un script."],
  ["xlsx", "Classeur Excel", "Les chiffres, les lois avec un tirage vivant, et 2 000 tirages de tous les blocs."],
  ["tex", "Document explicatif (LaTeX)", "Chaque bloc, ses formules, son calcul étape par étape et sa courbe, à compiler en PDF."]];
$("#export-open").onclick = () => {
  const box = $("#export"), say = box.querySelector(".say");
  say.textContent = "";
  const code = () => { box.close(); showCode(); };
  const get = kind => async () => {
    say.className = "say"; say.textContent = kind === "tex" ? "Écriture du document… SymPy développe chaque calcul, une demi-minute au plus." : "Préparation du fichier…";
    try {
      const f = await post("/api/export", { graph: payload(root, root.custom), kind, title: tabs.length > 1 ? tab.name : String($("#file").textContent).replace(/\.json$/, "") });
      download(f.data ? Uint8Array.from(atob(f.data), c => c.charCodeAt(0)) : f.text, f.name, f.mime); say.textContent = `${f.name} est téléchargé.`;
    } catch (e) { say.className = "say error"; say.textContent = e.message; }
  };
  box.querySelector(".body").replaceChildren(cards([["Code Python", "Le même calcul, à lancer sans ce site.", code], ...FORMATS.map(([k, name, text]) => [name, text, get(k)])]));
  if (!box.open) box.showModal();
};
$("#copy").onclick = async () => { await navigator.clipboard.writeText(python); $("#copy").textContent = "Copié"; };
let width = innerWidth;
addEventListener("resize", () => {
  if (!graph) return;             // projet pas encore chargé
  if (small.matches && innerWidth !== width) fit(); else drawWires();      // téléphone tourné
  width = innerWidth;
});
small.addEventListener("change", () => { if (graph) { sheet(""); fit(); } });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => inspect());

const project = web ? await web.project() : await (await fetch("/api/project")).json();
const X = exercises({ el, button, project, openTab: openExercise, go: () => teach(X.page), close: () => $("#learn").close(), solution: e => openExample({ title: `Solution : ${e.title}`, look: e.why, graph: e.graph, select: e.select }), graph: () => root, phone: () => small.matches,
  give: d => { insert("dataset", d.name, { data: d.text }, ...freeSpot(blocks.dataset)); showNew(); } });
matrices = project.graph.matrices ?? {};
const opened = tabsOf(project.graph, g => g);
tabs = opened.made; ({ root } = opened.main); graph = root;
const simple = () => ({ ...Object.fromEntries(project.blocks.map(b => [b.type, b])), ...PANELS });
blocks = simple();
units.setTable(project.units);
register();
let first = opened.main, aside = null;
try { aside = JSON.parse(localStorage.getItem(ASIDE)); } catch { /* stockage refusé */ }
if (aside) tabs.unshift(first = newTab(freeTab("Mon projet"), aside));
const { got, broken } = await receive();
if (got) tabs.push(first = got);
addEventListener("hashchange", () => location.hash.startsWith("#p=") && location.reload());
for (const group of new Set(project.examples.map(e => e.group)))
  $("#examples .body").append(el("h3", {}, group), el("div", { className: "cards" }, ...project.examples.filter(e => e.group === group).map(e => {
    const b = button("", () => { $("#examples").close(); openExample(e); });
    b.dataset.example = e.id; b.append(el("b", {}, e.title), el("span", {}, e.text));
    return b;
  })));
$("#file").textContent = project.file; document.title = project.file + " · distgraph";
// Les mêmes blocs à deux endroits : le ruban sur un grand écran, la liste « + Bloc » sur un téléphone.
const asBlock = (type, label, help, made = false, family) => ({ block: true, id: type, label, help, made, family, make: inner => paletteItem(type, label, help, made, inner) });
const asAction = (id, label, help, run) => ({ id, label, help, make: inner => { const b = button("", run, { title: help }); b.append(...inner); return b; } });
const LEARN = [asAction("exercises", "Exercices", "Des questions du collège à l'expert, avec une réponse vérifiée.", () => teach(X.page)), asAction("example", "Exemples", "Des projets tout prêts pour découvrir.", () => $("#example").click()), asAction("trades", "Usages par métier", "Une question typique de ton métier, et un projet prêt à ouvrir.", () => teach(trades)),
  asAction("guide", "Quelle loi choisir ?", "Quelques questions pour trouver la bonne loi.", () => teach(() => guide("start"))), asAction("sheets", "Fiches des lois", "Chaque loi dans la vie courante, et l'effet de ses réglages.", () => teach(sheets)), asAction("lexicon", "Lexique", "Les mots des probabilités, en une phrase et un dessin.", () => teach(lexicon))];
const tools = { "Apprendre": LEARN };
for (const b of project.blocks) if (!b.old) (tools[b.group] ??= []).push(asBlock(b.type, b.label, b.help, !!b.made, b.law ?? undefined));
const FIRST = ["normal", "uniform", "die", "binomial", "exponential", "poisson"], rank = b => (FIRST.indexOf(b.id) + 1 || 99);
tools["Lois de probabilité"] = tools["Lois de probabilité"].map(b => rank(b) < 99 ? { ...b, family: "Les plus courantes" } : b).sort((a, b) => rank(a) - rank(b));
// « Formule libre » remplace souvent trois ou quatre blocs : elle reste visible dans le ruban, même étroit.
tools["Opérations sur les variables"].sort((a, b) => (b.id === "add") - (a.id === "add") || (b.id === "formula") - (a.id === "formula"));
tools["Estimation et inférence"].unshift(asAction("measures", "Ajuster une loi à des mesures", "Importe tes mesures (CSV, Excel) et trouve la loi qui leur ressemble.", measures));
const views = Object.fromEntries(["scope", "profile", "curve", "map"].map(t => [t, asBlock(t, PANELS[t].label, PANELS[t].help)]));
const listed = (title, items) => { const f = folding(title, ...items.map(i => i.make([i.label, ...(i.made ? [el("span", { className: "puzzle" }, " " + PUZZLE)] : [])]))); f.classList.add("in-ribbon"); return f; };
for (const [title, items] of Object.entries(tools)) {
  if (title === "Entrées et sorties") { $("#edges").append(folding(title, ...items.map(i => i.make([i.label])))); continue; }
  if (title === "Lois de probabilité") {
    $("#palette").append(listed("Représentation des lois", [views.scope, views.profile]), listed("Analyse de sensibilité", [views.curve, views.map]));
    continue;
  }
  $("#palette").append(listed(title, items));
}
// En haut de la liste du téléphone : chercher un bloc, puis les lois courantes.
const drawnItem = i => { const s = el("span", { className: "draw" }); s.innerHTML = icon(i.id); return i.make([s, el("span", {}, i.label, ...(i.made ? [" " + PUZZLE] : []))]); };
const laws = tools["Lois de probabilité"], bare = t => t.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
const everyTool = [...laws, ...Object.values(views), ...Object.entries(tools).filter(([t]) => !["Lois de probabilité", "Entrées et sorties"].includes(t)).flatMap(([, items]) => items)];
const seek = $("#seek"), found = $("#found"), common = el("section", { className: "common" }, el("h2", {}, "Les plus courantes"), ...laws.filter(b => rank(b) < 99).map(drawnItem));
$("#quick").append(el("div", { className: "actions" }, button("Exercices", () => teach(X.page)), button("Quelle loi choisir ?", () => teach(() => guide("start")))), common, listed("Toutes les lois", laws));
// Les mots de tous les jours, quand le nom du bloc est celui du cours.
const EVERYDAY = { mul: "multiplier fois", add: "additionner ajouter total plus", sub: "soustraire enlever écart moins", div: "diviser rapport partager", affine: "multiplier ajouter convertir", compare: "dépasser dépasse au moins au plus supérieur inférieur plus grand plus petit égal seuil chance probabilité question", logic: "au moins un tous plusieurs conditions",
  geometric: "premier succès essais avant de réussir jusqu'à", hypergeometric: "cartes sans remise urne boules tirer lot loterie", chi2: "chi carré khi2 variance", dataset: "csv excel fichier importer données colonnes", regression: "droite prédire prévoir prix tendance machine learning", logistic: "prédire oui non classer probabilité machine learning", naive_bayes: "spam classer catégorie machine learning", groups: "clusters segments mélange gaussiennes", bootstrap: "rééchantillonner intervalle confiance précision", quality: "erreur score validation croisée précision matrice confusion",
  poisson: "appels par heure pannes clients arrivées", binomial: "pièce pile face succès réussites fois", exponential: "attente bus durée panne", normal: "cloche taille gauss", uniform: "au hasard entre", given: "sachant si on sait", conditional: "sachant si on sait quand dépasse seuil supérieur inférieur égal tronquer filtrer garder seulement", fresh: "relancer nouveau tirage", kth: "troisième deuxième second ranger classer trier rang meilleur", reduce: "troisième ranger classer trier meilleurs somme moyenne maximum étendue", threshold: "dépasse dépassé limite valeur centile", max: "meilleur le plus grand", min: "pire le plus petit premier", repeat: "plusieurs fois moyenne lancers échantillon", linked: "liées liés corrélation ensemble", joint: "corrélation lien liées pearson", mixture: "deux origines fournisseurs", response: "barème tarif", formula: "calcul équation", accelerated: "arrhenius température chaleur chaud vieillir vieillissement four weibull fiabilité", rare: "événement rare une chance sur million milliard", likelihood: "bayes provenance origine a posteriori vient de quelle machine lequel sachant", learned: "bayes a posteriori a priori croyance proportion inconnue", precision: "marge précision sondage", best_order: "stock commande coût manquer gâcher", power: "taille échantillon combien de patients mesures bilatéral" };
/** D'abord le nom exact, puis un mot du nom, puis un mot de l'explication. */
function search(text) {
  // Un accent tapé compte : « dé » ne doit pas trouver tous les « de ».
  const typed = text.trim().toLowerCase().normalize("NFC"), form = bare(typed) === typed ? bare : t => t.toLowerCase().normalize("NFC"), q = form(typed);
  const starts = t => form(t).split(/[^\p{L}\p{N}]+/u).some(w => w.startsWith(q));
  const score = i => form(i.label) === q ? 0 : starts(i.label) || form(i.label).startsWith(q) ? 1 : q.length > 2 && form(EVERYDAY[i.id] ?? "").includes(q) ? 1.5 : q.length > 2 && (form(i.label).includes(q) || form(i.help).includes(q)) ? 2 : 9;
  return !q ? [] : everyTool.map(i => [score(i), i]).filter(([s]) => s < 9).sort((a, b) => a[0] - b[0]).slice(0, 14).map(([, i]) => i);
}
function hunt() {
  const q = seek.value.trim(), hits = search(q);
  $("#palette").classList.toggle("hunting", !!q); found.hidden = !q;
  if (!q) return;
  found.replaceChildren(...(hits.length ? hits.map(drawnItem) : [el("p", {}, `Aucun bloc pour « ${seek.value.trim()} ». Essaie un mot plus court.`)]));
}
seek.oninput = hunt;
/** Ce bloc peut-il se brancher à cette sortie, ou nourrir cette entrée ? */
function suits(type, { id, port, out }) {
  const b = blocks[type], here = node(id);
  if (!b || !here) return false;
  const gives = (t, n) => t === "dataset" ? "données" : (blocks[t].output ?? "").includes("0 ou 1") ? "0 ou 1" : n && results[n]?.vector ? "vecteur" : "";
  const fits = (need, have) => !["données", "0 ou 1", "vecteur"].includes(need) ? have !== "données" : need === have || need === "vecteur" && (have === "données" || type === "vector" || type === "stack");
  return out ? b.inputs.some(i => fits(i.accepts, gives(here.type, id))) : !b.panel && fits(blocks[here.type].inputs[+port.dataset.port]?.accepts, gives(type));
}
const picking = picker({ el, groups: tools, all: everyTool, search, suits, more: () => sheet("palette"),
  choose: (i, from) => {
    if (!i.block) return i.make([]).click();
    if (!from.id) return add(i.id, from.auto ? null : [from.x, from.y]);
    const box = layer.querySelector(`[data-id="${from.id}"]`), port = box?.querySelector(from.out ? ".port.out" : `.port.in[data-port="${from.port.dataset.port}"]`);
    if (port) addBeside(i.id, { id: from.id, port, out: from.out });
  } });
for (const id of ["concise", "show-concise"]) $("#" + id).onclick = () => { if (small.matches) sheet(""); setConcise(!concise); };
for (const id of ["concise-parts", "show-parts"]) $("#" + id).onclick = e => chooseParts(e.currentTarget);
addEventListener("pointerdown", e => { if (!$("#parts").hidden && !e.target.closest("#parts, #concise-parts, #show-parts")) $("#parts").hidden = true; }, true);
addEventListener("keydown", e => { if (e.key === "Escape") $("#parts").hidden = true; });
$("#show-picker").onclick = e => { const r = e.currentTarget.getBoundingClientRect(); sheet(""); picking.shown ? picking.close() : picking.open({ x: innerWidth / 2, y: r.top - 4, auto: true }); };
$("#palette").addEventListener("click", e => { if (e.target.closest(".item, #found button") && seek.value) { seek.value = ""; hunt(); } });
// Sur un grand écran, les onglets rejoignent la première ligne et quelques commandes vont dans le ruban.
for (const id of ["undo", "redo", "choose", "concise", "concise-parts", "fit", "studies"]) { const b = $("#" + id), text = b.textContent; b.setAttribute("aria-label", text); b.innerHTML = icon(id); b.append(el("span", { className: "short" }, text)); }
const home = ["web", "talk", "example", "studies", "share-it", "photo", "choose", "concise", "concise-parts", "export-open", "fit"].map(id => [$("#" + id), document.createComment(id)]);
for (const [b, mark] of home) b.before(mark);
// Sur téléphone, comme dans draw.io : une seule ligne en haut, et le reste derrière ☰.
const drawer = $("#drawer"), shut = () => { drawer.hidden = true; $("#more").setAttribute("aria-expanded", false); };
const key = button("Légende", () => $("#legend").classList.toggle("open"));
$("#more").onclick = () => { drawer.hidden = !drawer.hidden; $("#more").setAttribute("aria-expanded", !drawer.hidden); };
drawer.addEventListener("click", e => { if (e.target.closest("button")) shut(); });
drawer.addEventListener("change", shut);
addEventListener("pointerdown", e => { if (!drawer.hidden && !drawer.contains(e.target) && !e.target.closest("#more")) shut(); }, true);
const bar = ribbon({ el, groups: tools, fixed: { "Observer": [...Object.values(views), { node: $("#studies") }], "Sélection": [{ node: $("#choose") }, { node: $("#concise") }, { node: $("#concise-parts") }, { node: $("#fit") }] } });
function place() {
  for (const [b, mark] of home) { mark.after(b); b.classList.remove("tool"); }
  $("#concise").hidden = $("#concise-parts").hidden = small.matches;          // sur téléphone, il est en bas
  $("#file").after($("#tabs")); shut(); around();
  if (small.matches) drawer.append(...["example", "talk", "studies", "choose", "share-it", "photo", "export-open", "web"].map(id => $("#" + id)), key);
  else { key.remove(); bar.redraw(); }
}
place(); small.addEventListener("change", place);
foldLabel();
if (web) {
  $("#web").hidden = false;
  $("#save-file").onclick = () => download(JSON.stringify(everything(), null, 2), "projet.json", "application/json");
  $("#open-file").onchange = async e => {
    const file = e.target.files[0]; e.target.value = "";
    if (!file) return;
    try {
      const { made, main } = tabsOf(JSON.parse(await file.text()), g => C.clean(g, simple()), file.name.replace(/\.json$/i, ""));
      const old = blank() ? tab : null;
      for (const t of made) { t.name = freeTab(t.name); tabs.push(t); }
      switchTo(main); if (old) closeTab(old, true);
    } catch { status("Ce fichier n'est pas un projet distgraph.", true); }
  };
  web.onProgress(text => status(text));
}
$("#legend button").onclick = () => $("#legend").classList.toggle("open");
assistant();
load(first);
if (got) received(got);
if (got || aside) save().then(ok => { if (ok) try { localStorage.removeItem(ASIDE); } catch { /* idem */ } });
clearTimeout(evalTimer); await compute(); if (broken) status(broken, true); else if (web) $("#status").className !== "bad" && status("");
if (tab === first && !first.past.length) fit();
