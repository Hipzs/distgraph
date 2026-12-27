// Étudier un projet : d'où vient l'incertitude, hasard ou ignorance, trouver un réglage, scénarios, meilleur réglage, preuve du calcul.
// `ui` : les outils et l'état d'app.js. Les calculs sont dans analysis.py, solve.py, optimize.py et sweep.py.

export const FIGURES = { mean: "moyenne", std: "écart-type", quantile: "quantile", below: "probabilité d'être ≤", above: "probabilité d'être ≥" };

export default function studies(ui) {
  const { el, button, table, fmt, pct, numeric, R, post, payload, node, changed } = ui;
  const answers = {};           // « bloc:question » -> {at, busy, error, result}
  const num = (value, label, set, props = {}) => {
    const i = el("input", { value: value === undefined || value === null ? "" : String(value).replace(".", ","), inputMode: "decimal", "aria-label": label, ...props });
    i.onchange = () => { const v = numeric(i.value), ok = typeof v === "number" || i.value.trim() === ""; i.setAttribute("aria-invalid", !ok); if (ok) set(typeof v === "number" ? v : undefined); };
    return i;
  };
  const select = (label, options, value, set) => {
    const s = el("select", { "aria-label": label }, ...options.map(([v, l]) => el("option", { value: v }, l)));
    s.value = value; s.onchange = () => set(s.value);
    return s;
  };
  /** Pose une question au moteur, et garde la réponse tant que le projet ne change pas. */
  async function ask(key, path, body, redraw) {
    const run = answers[key] = { at: ui.snapshot(), busy: true };
    redraw();
    try { run.result = await post(path, body); } catch (e) { run.error = e.message; }
    run.busy = false;
    if (answers[key] === run) redraw();
  }
  const answer = key => answers[key]?.at === ui.snapshot() ? answers[key] : null;

  /** Les réglages qu'on peut chercher : les variables, puis les nombres écrits dans les blocs (tous, ou ceux en amont de `id`). */
  function knobs(id) {
    const g = ui.graph(), seen = new Set(), todo = id ? [id] : g.nodes.map(n => n.id);
    while (todo.length) { const i = todo.pop(); if (seen.has(i)) continue; seen.add(i); if (id) todo.push(...g.edges.filter(e => e.to === i).map(e => e.from)); }
    const inBlocks = g.nodes.filter(n => seen.has(n.id) && !ui.blocks()[n.type].panel).flatMap(n => ui.blocks()[n.type].params
      .filter(p => ["int", "float"].includes(p.kind) && p.name !== "dim" && typeof numeric(n.params[p.name] ?? p.default) === "number" && !ui.unused(n, p))
      .map(p => [`${n.id}/${p.name}`, `${n.name} : ${p.label}`]));
    return [...g.variables.map(v => [v.name, v.name]), ...inBlocks];
  }
  const valueOf = k => { const v = ui.graph().variables.find(v => v.name === k); if (v) return v.value; const [id, p] = k.split("/"), n = node(id); return +numeric(n?.params[p] ?? ui.blocks()[n?.type]?.params.find(q => q.name === p)?.default); };
  const put = (k, x) => { const v = ui.graph().variables.find(v => v.name === k), [id, p] = k.split("/"); if (v) v.value = x; else { const old = ui.units.read(String(node(id).params[p] ?? "")); node(id).params[p] = old ? ui.units.write(x, old.unit) : x; } };
  const nameOf = k => knobs().find(([v]) => v === k)?.[1] ?? k;
  const round = x => +x.toPrecision(10);

  // --- trouver un réglage : le calcul à l'envers ------------------------------------------
  let quest = {};
  function solving(n, r) {
    const fixed = r.metric !== undefined ? "résultat" : r.detection ? "Pd" : r.versus ? ui.versusLabel(r.versus) : ui.isChance(n) ? "probabilité" : "";
    const names = knobs(n.id), title = el("h2", {}, "Trouver un réglage"), q = quest;
    if (!names.length) return [title, el("p", {}, "Ajoute une variable, par exemple un SNR, et je cherche la valeur qui donne le résultat voulu.")];
    if (q.node !== n.id) Object.assign(q, { node: n.id, variable: q.variable === "*" ? "" : q.variable, target: fixed && fixed !== "résultat" ? "0,9" : "", stat: "mean", level: "", result: null, error: "" });
    if (q.variable !== "*" && !names.some(([k]) => k === q.variable)) q.variable = (names.find(([k]) => /snr|rsb/i.test(k)) ?? names[0])[0];
    if (q.at !== ui.snapshot()) { q.result = q.all = null; q.error = ""; }
    const reset = () => { q.result = q.all = null; q.error = ""; ui.inspect(); };
    const pick = select("Réglage à trouver", [...names, ...(names.length > 1 ? [["*", "Essayer chacun"]] : [])], q.variable, v => { q.variable = v; reset(); });
    const what = fixed ? "" : select("Chiffre voulu", Object.entries(FIGURES), q.stat, v => { q.stat = v; q.level = v === "quantile" ? "0,95" : ""; reset(); });
    const target = el("input", { value: q.target, inputMode: "decimal", "aria-label": "Valeur voulue" }), level = el("input", { value: q.level, inputMode: "decimal", "aria-label": q.stat === "quantile" ? "Probabilité du quantile" : "Seuil" });
    pick.dataset.key = "solve:variable"; target.dataset.key = "solve:target"; level.dataset.key = "solve:level";
    const go = el("button", { disabled: !!q.busy }, q.busy ? "Recherche…" : "Trouver");
    target.oninput = () => { q.target = target.value; }; level.oninput = () => { q.level = level.value; };
    target.onkeydown = level.onkeydown = e => { if (e.key === "Enter") go.click(); };
    go.onclick = async () => {
      const goal = numeric(target.value), at = numeric(level.value), needs = !fixed && ["quantile", "below", "above"].includes(q.stat);
      const run = quest = { ...quest, target: target.value, goal, at: ui.snapshot(), result: null, all: null, error: "" };
      if (typeof goal !== "number" || needs && typeof at !== "number") { run.error = needs ? "Écris les deux nombres, par exemple 0,95 et 10." : "Écris la valeur voulue, par exemple 0,9."; return ui.inspect(); }
      run.busy = true; ui.inspect();
      const many = run.variable === "*";
      try {
        const out = await post("/api/solve", { graph: payload(), node: ui.keyOf(n.id), variable: many ? names.map(([k]) => k).slice(0, 12) : run.variable, target: goal, stat: fixed ? "mean" : run.stat, ...(needs ? { level: at } : {}) });
        if (many) run.all = out.all; else run.result = out;
      } catch (e) { run.error = e.message; }
      run.busy = false;
      if (quest === run) ui.inspect();
    };
    const label = fixed || (q.stat === "mean" ? "𝔼" : q.stat === "quantile" ? `quantile ${q.level}` : q.stat === "std" ? "écart-type" : `P(${q.stat === "below" ? "≤" : "≥"} ${q.level})`);
    const out = [title, el("div", { className: "solve" }, el("label", {}, "Je veux ", what || el("b", {}, fixed)), ...(!fixed && ["quantile", "below", "above"].includes(q.stat) ? [level] : []), el("label", {}, "=", target)),
      el("div", { className: "solve" }, el("label", {}, "en changeant ", pick), go)];
    if (q.error) out.push(el("div", { className: "error" }, q.error));
    const use = (k, x) => button("Utiliser cette valeur", () => { put(k, round(x)); changed(); });
    if (q.all) out.push(el("p", {}, "Un seul réglage change à la fois. Touche une valeur pour l'utiliser."), table(["Réglage", "Aujourd'hui", "Il faudrait"], q.all.map(a =>
      [nameOf(a.name), fmt(valueOf(a.name)), a.error ? "impossible seul" : button(fmt(a.value), () => { put(a.name, round(a.value)); changed(); }, { title: "Utiliser cette valeur" })])));
    if (q.result) {
      const s = q.result, name = nameOf(q.variable);
      out.push(el("div", { className: "found" }, el("b", {}, `${name} = ${fmt(s.value)}`), use(q.variable, s.value)));
      if (s.formula.length) out.push(el("div", { className: "formulas" }, ...s.formula.map(f => ui.math(f))));
      if (s.points.length > 2) out.push(ui.solutionChart({ ...q, variable: name }, label));
      const off = Math.abs(s.mean - q.goal) > 1e-3 * Math.max(Math.abs(q.goal), 1e-9);
      out.push(el("p", {}, (s.whole ? `Plus proche entier qui atteint la cible : ${label} = ${fmt(s.mean)}. ` : off && s.exact ? `${label} saute par paliers : ${fmt(s.mean)} ici. ` : "") + (s.exact ? "Calcul exact, au plus près de la valeur actuelle." : "Valeur approchée : ce bloc est simulé.")));
    }
    return out;
  }

  // --- dans le panneau d'un résultat -------------------------------------------------------
  const upstream = id => { const seen = new Set(), todo = [id]; while (todo.length) { const i = todo.pop(); if (!seen.has(i)) { seen.add(i); todo.push(...ui.graph().edges.filter(e => e.to === i).map(e => e.from)); } } return ui.graph().nodes.filter(n => seen.has(n.id)); };
  let open = "";
  function panel(n, r) {
    if (ui.blocks()[n.type].law || r.nature === "point" && r.metric === undefined) return [];
    const show = k => { open = open === `${n.id}:${k}` ? "" : `${n.id}:${k}`; if (open && k === "influence" && !answer(open)) ask(open, "/api/influence", { graph: payload(), node: ui.keyOf(n.id) }, ui.inspect); else ui.inspect(); };
    const tab = (k, label) => { const b = button(label, () => show(k)); b.setAttribute("aria-pressed", open === `${n.id}:${k}`); return b; };
    const out = [el("h2", {}, "Comprendre l'incertitude"), el("div", { className: "modes" }, ...(r.metric === undefined ? [tab("influence", "D'où vient-elle ?")] : []), tab("ignorance", "Hasard ou ignorance ?"))];
    const a = answer(open), said = a?.busy ? [el("p", {}, "Calcul en cours…")] : a?.error ? [el("div", { className: "error" }, a.error)] : a ? R.full(a.result.report) : [];
    if (open === n.id + ":influence") {
      if (!a) ask(open, "/api/influence", { graph: payload(), node: ui.keyOf(n.id) }, ui.inspect);
      out.push(...said);
    }
    if (open === n.id + ":ignorance") {
      const near = upstream(n.id).filter(m => ui.blocks()[m.type].law && m.id !== n.id), run = button("Séparer les deux", () => ask(open, "/api/ignorance", { graph: payload(), node: ui.keyOf(n.id) }, ui.inspect));
      out.push(el("p", {}, "Le hasard restera toujours, comme un dé. L'ignorance, c'est une valeur fixe que tu connais mal, comme le vrai réglage d'une machine. Coche ce que tu connais mal, ou donne un ± à une variable."),
        el("div", { className: "vague" }, ...near.map(m => { const c = el("input", { type: "checkbox", checked: !!m.unknown }); c.onchange = () => { if (c.checked) m.unknown = true; else delete m.unknown; changed({ compute: false }); ui.inspect(); }; return el("label", {}, c, m.name); }),
          ...ui.graph().variables.map(v => el("label", {}, `${v.name} = ${ui.showValue(v)} ±`, num(v.unit && v.spread ? ui.units.write(v.spread, v.unit) : v.spread, "Écart-type de " + v.name, x => { if (x > 0) v.spread = x; else delete v.spread; changed({ compute: false }); ui.inspect(); })))), run, ...said);
    }
    return out;
  }

  // --- la fenêtre « Étudier » ---------------------------------------------------------------
  const box = document.querySelector("#study"), body = box.querySelector(".body");
  let page = "scenarios";
  const PAGES = { scenarios: "Scénarios", best: "Meilleur réglage", proof: "Preuve du calcul" };
  const real = () => ui.graph().nodes.filter(n => { const r = ui.results()[n.id]; return r && !r.error && !r.vector && !r.complex; });
  const last = () => { const g = ui.graph(), used = new Set(g.edges.filter(e => !ui.blocks()[node(e.to).type].panel).map(e => e.from)); return real().filter(n => !used.has(n.id)); };
  function draw() {
    if (!box.open) return;
    const active = document.activeElement?.dataset?.key;
    body.replaceChildren(el("div", { className: "modes" }, ...Object.entries(PAGES).map(([k, l]) => { const b = button(l, () => { page = k; draw(); }); b.setAttribute("aria-pressed", page === k); return b; })), ...{ scenarios, best, proof }[page]());
    if (active) body.querySelector(`[data-key="${CSS.escape(active)}"]`)?.focus();
  }
  const keep = () => { changed({ redraw: false, compute: false }); draw(); };

  /** Plusieurs jeux de valeurs, côte à côte. */
  function scenarios() {
    const g = ui.graph(), list = g.scenarios ??= [];
    const out = [el("p", {}, "Donne plusieurs valeurs aux variables, et compare les résultats. Une case vide garde la valeur actuelle.")];
    if (!g.variables.length) return [...out, el("p", {}, "Ajoute d'abord une variable (« Ajouter une variable »), et écris-la dans un bloc.")];
    const all = last(), wanted = all.slice(0, 8), a = answer("scenarios");
    const cols = [{ name: "Aujourd'hui", values: {} }, ...list];
    const grid = el("table", { className: "grid-of" }, el("thead", {}, el("tr", {}, el("th", {}, ""), el("th", {}, "Aujourd'hui"), ...list.map((s, i) => { const t = el("input", { value: s.name, "aria-label": "Nom du scénario" }); t.onchange = () => { s.name = t.value.trim() || `Scénario ${i + 1}`; keep(); }; return el("th", {}, t); }))),
      el("tbody", {}, ...g.variables.map(v => el("tr", {}, el("th", {}, v.name), el("td", {}, ui.showValue(v)), ...list.map((s, i) => { const f = num(v.unit && s.values[v.name] !== undefined ? ui.units.write(s.values[v.name], v.unit) : s.values[v.name], `${v.name}, ${s.name}`, x => { if (x === undefined) delete s.values[v.name]; else s.values[v.name] = x; keep(); }, { placeholder: ui.showValue(v) }); f.dataset.key = `scenario:${i}:${v.name}`; return el("td", {}, f); }))),
        ...(list.length ? [el("tr", {}, el("th", {}, ""), el("td", {}, ""), ...list.map((s, i) => el("td", {}, button("Utiliser", () => { for (const v of g.variables) if (v.name in s.values) v.value = s.values[v.name]; changed(); draw(); }), button("×", () => { list.splice(i, 1); keep(); }, { "aria-label": "Supprimer " + s.name, className: "remove" }))))] : [])));
    const add = button("Ajouter un scénario", () => { if (list.length < 8) list.push({ name: ["Optimiste", "Pessimiste"][list.length] ?? `Scénario ${list.length + 1}`, values: {} }); keep(); });
    const run = button("Comparer", async () => {
      const mine = answers.scenarios = { at: ui.snapshot(), busy: true }; draw();
      try {
        const rows = [], points = cols.map(s => Object.fromEntries(g.variables.map(v => [v.name, s.values[v.name] ?? v.value])));
        while (rows.length < points.length) rows.push(...(await post("/api/sweep", { graph: payload(), nodes: wanted.map(n => n.id), points: points.slice(rows.length), more: true })).rows);
        mine.result = { rows, names: cols.map(s => s.name), nodes: wanted.map(n => n.id) };
      } catch (e) { mine.error = e.message; }
      mine.busy = false; if (answers.scenarios === mine) draw();
    }, { className: "main", disabled: !list.length || !!a?.busy || !wanted.length });
    out.push(el("div", { className: "scroll" }, grid), el("div", { className: "actions" }, add, run));
    if (a?.busy) out.push(el("p", {}, "Calcul des scénarios…"));
    if (a?.error) out.push(el("div", { className: "error" }, a.error));
    if (a?.result) {
      const { rows, names, nodes } = a.result;
      for (const id of nodes) {
        const n = node(id), share = ui.isChance(n), show = share ? pct : fmt, now = rows[0][id], got = rows.map(r => r[id]), fine = got.filter(r => !r.error && r.low !== null && r.high !== null);
        const lo = Math.min(...fine.map(r => share ? 0 : r.low)), hi = Math.max(...fine.map(r => share ? r.mean : r.high)), at = v => 100 * (v - lo) / (hi - lo || 1);
        out.push(el("h3", {}, n.name), el("div", { className: "ranges" }, ...got.flatMap((r, i) => {
          if (r.error) return [el("span", {}, names[i]), el("span", { className: "error" }, r.error), el("b", {}, "")];
          const gap = r.mean - now.mean, rail = el("i"), bar = el("u"), dot = el("b");
          if (share) { bar.style.left = "0"; bar.style.width = at(r.mean) + "%"; } else if (r.low !== null) { bar.style.left = at(r.low) + "%"; bar.style.width = Math.max(.5, at(r.high) - at(r.low)) + "%"; dot.style.left = Math.max(0, Math.min(100, at(r.mean))) + "%"; }
          rail.append(bar, ...(share ? [] : [dot]));
          return [el("span", {}, names[i]), rail, el("span", {}, show(r.mean) + (i && !now.error && gap ? ` (${gap > 0 ? "+" : "−"}${share ? pct(Math.abs(gap)).replace("%", "pts") : fmt(Math.abs(gap), 3)})` : ""))];
        })));
      }
      out.push(el("p", {}, "Trait : 9 cas sur 10 tombent dedans. Point : la moyenne. Une probabilité est tracée depuis 0."));
      if (all.length > wanted.length) out.push(el("p", {}, "Seuls les 8 premiers résultats sont comparés."));
    }
    return out;
  }

  /** Le meilleur réglage qui garde une contrainte. */
  function best() {
    const g = ui.graph(), names = knobs(), ends = real();
    if (!names.length || !ends.length) return [el("p", {}, "Il faut au moins un réglage et un résultat calculé.")];
    const s = g.search ??= { knobs: [], goal: { sense: "min", text: "" }, limit: null };
    const have = new Set(names.map(([k]) => k)), near = k => { const v = valueOf(k); return v > 0 ? [round(v / 4), round(v * 4)] : v < 0 ? [round(v * 3), round(-v)] : [-5, 5]; };
    s.knobs = s.knobs.filter(k => have.has(k.name));
    if (!s.knobs.length) { const [from, to] = near(names[0][0]); s.knobs.push({ name: names[0][0], from, to }); }
    const blocks = ends.map(n => [n.id, n.name]), figure = (what, key) => [select("Résultat", blocks, what.node, v => { what.node = v; keep(); }), ...(ui.isChance(node(what.node)) || ui.results()[what.node]?.metric !== undefined ? [] : [select("Chiffre", Object.entries(FIGURES), what.stat ?? "mean", v => { what.stat = v; what.at = v === "quantile" ? .95 : undefined; keep(); }), ...(["quantile", "below", "above"].includes(what.stat) ? [num(what.at, "Précision du chiffre " + key, x => { what.at = x; keep(); })] : [])])];
    for (const w of [s.goal, s.limit]) if (w?.node && !blocks.some(([id]) => id === w.node)) w.node = blocks.at(-1)[0];
    const out = [el("p", {}, "Je cherche le réglage le moins cher, ou le meilleur, qui respecte ta limite.")];
    out.push(el("h3", {}, "Ce que je peux changer"), ...s.knobs.map((k, i) => el("div", { className: "solve" }, select("Réglage", names, k.name, v => { const [from, to] = near(v); s.knobs[i] = { name: v, from, to }; keep(); }), el("label", {}, "de", num(k.from, "Début", x => { k.from = x; keep(); })), el("label", {}, "à", num(k.to, "Fin", x => { k.to = x; keep(); })),
      ...(s.knobs.length > 1 ? [button("×", () => { s.knobs.splice(i, 1); keep(); }, { className: "remove", "aria-label": "Retirer ce réglage" })] : []))));
    if (s.knobs.length < 3 && s.knobs.length < names.length) out.push(button("Ajouter un réglage", () => { const k = names.find(([v]) => !s.knobs.some(o => o.name === v))[0], [from, to] = near(k); s.knobs.push({ name: k, from, to }); keep(); }));
    const cost = el("input", { value: s.goal.text ?? "", placeholder: g.variables.length ? `100 + 3*${g.variables[0].name}` : "ajoute des variables", "aria-label": "Formule du coût", spellcheck: false }); cost.onchange = () => { s.goal.text = cost.value; keep(); };
    out.push(el("h3", {}, "Ce que je veux"), el("div", { className: "solve" }, select("Sens", [["min", "le plus petit"], ["max", "le plus grand"]], s.goal.sense, v => { s.goal.sense = v; keep(); }),
      select("Objectif", [["text", "coût, par une formule"], ["node", "résultat d'un bloc"]], s.goal.node ? "node" : "text", v => { if (v === "node") s.goal.node = blocks.at(-1)[0]; else delete s.goal.node; keep(); }), ...(s.goal.node ? figure(s.goal, "voulu") : [cost])));
    const limit = el("input", { type: "checkbox", checked: !!s.limit }); limit.onchange = () => { s.limit = limit.checked ? { node: blocks.at(-1)[0], op: "<=", value: .01 } : null; keep(); };
    out.push(el("h3", {}, el("label", {}, limit, " Avec une limite à respecter")));
    if (s.limit) out.push(el("div", { className: "solve" }, ...figure(s.limit, "limité"), select("Sens de la limite", [["<=", "au plus"], [">=", "au moins"]], s.limit.op, v => { s.limit.op = v; keep(); }), num(s.limit.value, "Limite", x => { s.limit.value = x; keep(); })));
    const a = answer("best"), ready = s.goal.node || String(s.goal.text ?? "").trim();
    out.push(button(a?.busy ? "Recherche…" : "Chercher", () => ask("best", "/api/optimize", { graph: payload(), knobs: s.knobs, goal: s.goal, limit: s.limit }, draw), { className: "main", disabled: !!a?.busy || !ready }));
    if (!ready) out.push(el("p", {}, "Écris la formule du coût avec tes variables, par exemple 100 + 3*n."));
    if (a?.error) out.push(el("div", { className: "error" }, a.error));
    if (a?.result) {
      const o = a.result, share = w => w?.node && ui.isChance(node(w.node)) || ["below", "above"].includes(w?.stat) ? pct : fmt;
      if (!o.ok) out.push(el("div", { className: "error" }, `Aucun réglage de ces plages ne respecte la limite. Le plus proche donne ${share(s.limit)(o.level)}.`));
      out.push(table(["Réglage", "Aujourd'hui", o.ok ? "Le meilleur" : "Le plus proche"], Object.entries(o.values).map(([k, v]) => [nameOf(k), fmt(valueOf(k)), fmt(v, 5)])),
        R.stats([[s.goal.node ? "Résultat obtenu" : "Coût", s.goal.node && share(s.goal) === pct ? { p: o.cost } : o.cost], ...(s.limit ? [["Limite : " + share(s.limit)(s.limit.value), share(s.limit) === pct ? { p: o.level } : o.level]] : [])]),
        button("Utiliser ces réglages", () => { for (const [k, v] of Object.entries(o.values)) put(k, round(v)); changed(); draw(); }));
      if (o.curve) out.push(...R.lines({ title: "Ce qui a été essayé", xlab: nameOf(s.knobs[0].name), lines: [{ name: s.goal.node ? "objectif" : "coût", x: o.curve.x, y: o.curve.cost }], marks: [[Object.values(o.values)[0], "choisi"]] }) ?? [],
        ...(o.curve.level ? R.lines({ title: "Le résultat limité", xlab: nameOf(s.knobs[0].name), unit: share(s.limit) === pct ? "%" : "", lines: [{ name: "résultat", x: o.curve.x, y: o.curve.level }], marks: [[Object.values(o.values)[0], "choisi"]], levels: [[s.limit.value, "limite"]] }) ?? [] : []));
      out.push(el("p", {}, `${o.tried} réglages essayés. ` + (o.exact ? "Calcul exact." : "Résultats simulés, avec les mêmes tirages pour tous les réglages : garde une petite marge sur la limite.") + (o.late ? " Temps écoulé : la recherche pourrait encore s'affiner." : "") + (o.edge.length && o.ok ? ` ${o.edge.map(nameOf).join(", ")} est au bord de sa plage : élargis-la pour trouver peut-être mieux.` : "")));
    }
    return out;
  }

  /** De quoi refaire et défendre un résultat. */
  function proof() {
    const g = ui.graph(), a = answer("proof");
    const out = [el("p", {}, "Refait chaque simulation avec d'autres tirages, et dit si elle a assez tourné. Donne aussi tout ce qu'il faut pour retrouver les mêmes chiffres."),
      el("div", { className: "solve" }, el("label", {}, "Tirages ", select("Nombre de tirages", [[50000, "50 000"], [200000, "200 000"], [500000, "500 000"], [1000000, "1 million"], [2000000, "2 millions"]], String(g.draws ?? 200000), v => { if (+v === 200000) delete g.draws; else g.draws = +v; changed({ redraw: false }); draw(); })),
        el("label", {}, "Graine ", num(g.seed ?? 0, "Graine", x => { if (x > 0) g.seed = Math.round(x); else delete g.seed; changed({ redraw: false }); draw(); }))),
      button(a?.busy ? "Vérification…" : "Vérifier", () => ask("proof", "/api/proof", { graph: payload() }, draw), { className: "main", disabled: !!a?.busy })];
    if (a?.error) out.push(el("div", { className: "error" }, a.error));
    if (a?.result) out.push(...R.full(a.result.report), button("Télécharger la preuve (avec le projet)", () => ui.download(JSON.stringify({ calcul: Object.fromEntries(a.result.facts), resultats: a.result.rows.map(([bloc, calcul, moyenne, erreur, verdict]) => ({ bloc, calcul, moyenne, erreur, verdict })), projet: ui.whole() }, null, 2), "preuve.json", "application/json")));
    return out;
  }
  return { solving, panel, open: p => { if (p) page = p; if (!box.open) box.showModal(); draw(); }, forget: () => { quest = {}; open = ""; }, draw };
}
