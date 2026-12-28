// Les exercices : une page qui les liste, et un bandeau dans l'onglet de chacun pour répondre.
const DONE = "distgraph-exercices", NEAR = 0.08, RIGHT = 0.03;

/** « 1/3 », « 33,3 % », « 8,3 × 10⁻³ », « 5,4 °F » : le nombre écrit, ou null. */
export function readAnswer(text) {
  let t = String(text).trim().replace(/[\u00a0\u202f\s]/g, "").replace(/,/g, ".").replace(/−/g, "-").replace(/≈|~|env\.?|environ/gi, "");
  t = t.replace(/[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+/g, s => "^" + [...s].map(c => c === "⁻" ? "-" : "⁰¹²³⁴⁵⁶⁷⁸⁹".indexOf(c)).join("")).replace(/[×x*·]10\^?\(?(-?\d+)\)?/i, "e$1");
  const m = t.match(/^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(?:\/(\d+\.?\d*))?(%?)([^\d]*)$/i);
  if (!m || m[2] && !+m[2]) return null;
  return { value: +m[1] / (m[2] ? +m[2] : 1) / (m[3] ? 100 : 1), percent: !!m[3] };
}
/** Un message pour une erreur connue, ou "right", "near", "percent" (il manque sûrement le signe %), "wrong" ou "unread". */
export function judge(e, text) {
  const a = readAnswer(text);
  if (!a) return "unread";
  const trap = e.traps.find(([v]) => [a.value, a.percent || e.kind !== "chance" ? a.value : a.value / 100].some(x => Math.abs(x - v) <= (Math.abs(v) || .001) * .005));
  if (trap) return trap[1];
  const off = v => Math.abs(v - e.answer) / Math.abs(e.answer);
  if (off(a.value) <= RIGHT) return "right";
  if (e.kind === "chance" && !a.percent && off(a.value / 100) <= RIGHT) return "percent";
  if (e.kind === "chance" && [a.value, a.value / 100].some(v => v > 0 && v < 1 && Math.abs(1 - v - e.answer) <= RIGHT * Math.min(e.answer, 1 - e.answer))) return "C'est la chance du contraire. Relis ce que la question demande.";
  return off(a.value) <= NEAR ? "near" : "wrong";
}

export default function exercises({ el, button, project, openTab, solution, go, close, graph, phone, give }) {
  const all = project.exercises, of = id => all.find(e => e.id === id);
  const typed = {};          // une réponse commencée revient avec son onglet
  let done = {}, sort = "level";
  try { done = JSON.parse(localStorage.getItem(DONE)) ?? {}; } catch { /* stockage refusé : rien n'est retenu */ }
  const mark = (id, how) => { if (done[id] === "right") return; done[id] = how; try { localStorage.setItem(DONE, JSON.stringify(done)); } catch { /* idem */ } };
  const start = e => { close(); openTab(e); };

  function page() {
    const solved = all.filter(e => done[e.id] === "right").length, body = el("div", {});
    const draw = () => {
      const keys = sort === "level" ? Object.entries(project.levels) : [...new Set(all.map(e => e.chapter))].map(c => [c, c]);
      body.replaceChildren(...keys.flatMap(([key, name]) => [el("h3", {}, name), el("div", { className: "cards" }, ...all.filter(e => e[sort] === key).map(e => {
        const b = button("", () => start(e)), state = done[e.id];
        b.append(el("b", {}, (state === "right" ? "✔ " : "") + e.title), el("span", {}, e.text), el("small", {}, (sort === "level" ? e.chapter : project.levels[e.level]) + (state === "right" ? " · réussi" : state ? " · commencé" : "")));
        return b;
      }))]));
      for (const b of modes.children) b.setAttribute("aria-pressed", b.dataset.sort === sort);
    };
    const way = (key, name) => { const b = button(name, () => { sort = key; draw(); }); b.dataset.sort = key; return b; };
    const modes = el("div", { className: "modes" }, way("level", "Par niveau"), way("chapter", "Par thème"));
    draw();
    return [el("h2", {}, "Exercices"), el("p", {}, `Une question, un onglet vide, et une réponse vérifiée. Fais-les dans l'ordre que tu veux. ${solved ? `Réussis : ${solved} sur ${all.length}.` : ""}`), modes, body];
  }

  // L'exercice guidé : chaque étape est cochée quand le graphe la remplit, dans n'importe quel ordre.
  const has = (g, type) => g.nodes.filter(n => n.type === type), wired = g => g.edges.some(e => has(g, "die").some(n => n.id === e.from) && has(g, "compare").some(n => n.id === e.to) && e.port === 0);
  const STEPS = [
    [() => phone() ? "Touche « + Bloc », puis « Dé »." : "Clique sur « Dé », dans la barre du haut.", g => has(g, "die").length > 0],
    [() => phone() ? "Touche « + Bloc », cherche « comparer », et pose-le." : "Clique sur « Comparer », dans la barre du haut : ce bloc pose une question.", g => has(g, "compare").length > 0],
    [() => `${phone() ? "Touche" : "Clique"} le carré orange du dé, à droite, puis le carré « A » de « Comparer » : un fil les relie.`, wired],
    [() => "Dans « Comparer », écris 2 dans « Valeur de B » : la question devient « le dé dépasse-t-il 2 ? ».", g => wired(g) && has(g, "compare").some(n => String(n.params.value).replace(",", ".") === "2")],
  ];
  let steps = null, finished = false;
  function progress() {
    if (!steps?.isConnected) return;
    const g = graph(), done = finished ? [...STEPS, 0].map(() => true) : STEPS.map(([, ok]) => ok(g)), at = done.indexOf(false);
    const lines = [...STEPS.map(([say]) => say()), "Lis « P = » en bas de « Comparer », et écris cette réponse ci-dessous."];
    steps.replaceChildren(...lines.map((t, i) => el("li", { className: done[i] ? "ok" : i === (at < 0 ? STEPS.length : at) ? "now" : "" }, `${done[i] ? "✔" : i + 1 + "."} ${t}`)));
  }

  /** Le bandeau de l'exercice de cet onglet. */
  function bar(id) {
    const e = of(id), look = document.querySelector("#look");
    if (!e) return;
    const field = el("input", { "aria-label": "Ta réponse", placeholder: e.kind === "chance" ? "par ex. 25 % ou 1/4" : e.unit || "un nombre", autocomplete: "off", spellcheck: false, value: typed[id] ?? "" }), say = el("p", { className: "verdict", role: "status" });
    const next = () => { const i = all.indexOf(e), todo = [...all.slice(i + 1), ...all.slice(0, i)].find(x => done[x.id] !== "right"); return todo ? [button("Exercice suivant", () => start(todo), { className: "main" })] : []; };
    const check = ev => {
      ev?.preventDefault();
      const v = judge(e, field.value);
      if (v !== "unread") mark(e.id, v === "right" ? "right" : "tried");
      say.className = "verdict " + (v.includes(" ") ? "wrong" : v);
      if (e.guided) { finished = v === "right"; progress(); }
      if (v.includes(" ")) return say.replaceChildren(v);
      say.replaceChildren(...{ right: ["Juste ! " + e.why, ...next()], near: ["Presque. Vérifie les fils et les réglages, ou donne un chiffre de plus."], percent: [`Tu veux dire ${field.value.trim()} % ? Ajoute le signe %.`],
        wrong: ["Ce n'est pas ça. Relis la question, ou regarde l'indice."], unread: ["Écris un nombre : 0,25, 25 % ou 1/4."] }[v]);
    };
    const form = el("form", { className: "answer" }, field, el("button", { className: "main" }, "Vérifier"));
    form.onsubmit = check; field.oninput = () => { typed[id] = field.value; };
    look.replaceChildren(el("div", { className: "exo" }, el("p", {}, el("b", {}, e.title + (/[?!]$/.test(e.title) ? " " : ". ")), e.text), ...(e.guided ? [steps = el("ol", { className: "steps" })] : []), form, say),
      el("div", { className: "actions" }, ...(e.data ? [button("Poser les données", () => give(e.data), { className: "main" })] : []), button("Indice", () => { mark(e.id, "tried"); say.className = "verdict"; say.replaceChildren("Indice : " + e.hint); }), button("Voir une solution", () => { mark(e.id, "tried"); solution(e); }), button("Tous les exercices", go)),
      button("×", () => { look.hidden = true; }, { title: "Cacher la question", "aria-label": "Cacher la question", className: "remove" }));
    look.hidden = false;
    finished = false; progress();
  }
  return { page, bar, of, progress };
}
