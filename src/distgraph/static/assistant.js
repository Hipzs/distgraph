// Assistant : dit au modèle d'IA ce qu'il doit savoir du projet, puis vérifie et applique ses actions.
// Aucun accès à la page ici : testé par tests/test_assistant.py. Le modèle tourne dans llm.js.

// Le modèle parle français : blocs, réglages et choix portent pour lui les mots de l'interface, ou ceux-ci quand
// ils sont plus proches de ce que les gens disent. Un petit modèle confond `abs2` et `square`, pas leurs noms.
const TYPES = { interim: "arrêter un essai à temps", best_cut: "seuil au moindre coût", learned: "apprendre des mesures", precision: "précision d'une estimation", check: "vérifier ses prévisions", path: "évolution pas à pas", chain: "états qui s'enchaînent", rare: "événement très rare", strength: "résistance contre charge", uptime: "pannes et réparations", losses: "pertes cumulées", project: "planning d'un projet", echo: "écho radar", cfar: "seuil qui suit le bruit", symbols: "erreurs de transmission", table: "table de valeurs", extreme: "valeurs extrêmes", expert: "avis d'expert", drawn: "loi dessinée", logic: "et, ou, non", compare: "comparer", given: "sachant que", conditional: "sachant un seuil", mixture: "mélange", kth: "k-ième élément", sub: "différence", div: "quotient", threshold: "seuil", best_order: "combien prévoir", linked: "lier des entrées", stack: "réunir en vecteur", response: "table de réponse", apply: "fonction", fresh: "nouveau tirage", tolerance: "tolérances", system: "système de pièces", shortfall: "au-delà du pire cas", return_level: "période de retour", zone: "zone d'une position", bernoulli: "oui ou non", constant: "constante", modulus: "signal tournant", reduce: "résumer", repeat: "répéter", affine: "multiplier et ajouter", where: "si", db: "décibels", convert: "convertisseur", detect: "détection", distance: "écart", roc: "séparabilité", qq: "quantiles", likelihood: "vraisemblance", power: "puissance", joint: "lien" };
const SYNONYMS = { normal: ["gaussienne"], die: ["dés"], bernoulli: ["pile ou face"], exponential: ["exponentiel"] };
const PARAMS = {
  modulus: { radius: "module", m: "phases" }, complex_normal: { var: "variance", re: "partie réelle", im: "partie imaginaire" }, compare: { value: "valeur" }, conditional: { value: "seuil", high: "haut" }, affine: { a: "facteur", b: "ajout" },
  vector: { kind: "nature", n: "taille", mean: "moyenne" }, reduce: { i: "numéro", k: "k" }, repeat: { k: "k" }, logic: { k: "k" }, rare: { limit: "valeur" }, mixture: { p: "probabilité" }, threshold: { side: "côté", p: "probabilité" }, detect: { pfa: "fausse alarme" }, likelihood: { x: "valeur", prior: "probabilité" }, power: { n: "mesures", alpha: "risque", goal: "cible" }, table: { table: "lignes" },
  lognormal: { mu: "mu", sigma: "sigma" }, beta: { a: "alpha", b: "beta" }, student: { df: "degrés", loc: "centre" }, rayleigh: { power: "puissance" }, rice: { var: "variance" }, nakagami: { shape: "forme", power: "puissance" }, k_law: { shape: "forme", power: "puissance" }, db: { kind: "nature" },
};
const KEEP = { sum_top: "les k plus grands", sum_bottom: "les k plus petits", kth_largest: "seulement le k-ième plus grand", kth_smallest: "seulement le k-ième plus petit" };
const CHOICES = { repeat: KEEP, reduce: KEEP, apply: { abs: "module", abs2: "module au carré", phase: "phase" }, compare: { ">=": ">=", "<=": "<=" } };
const HINTS = {
  normal: "ou gaussienne, réelle", complex_normal: "bruit complexe", modulus: "signal complexe de module fixe", add: "de plusieurs blocs", mul: "de plusieurs blocs entre eux", max: "le plus grand de plusieurs blocs", min: "le plus petit de plusieurs blocs",
  sub: "A moins B", div: "A sur B", repeat: "plusieurs tirages du même bloc", affine: "avec des nombres fixes : facteur × X + ajout", apply: "transforme un bloc", compare: "X dépasse-t-il une valeur, ou un second bloc", fresh: "refait le même tirage, indépendant",
  distance: "de combien deux lois diffèrent", roc: "peut-on distinguer deux lois avec un seuil", qq: "compare la forme de deux lois", likelihood: "une valeur vient-elle de A ou de B", power: "chance de voir que deux lois diffèrent avec n mesures",
  joint: "deux variables sont-elles liées : corrélation",
  threshold: "valeur dépassée avec une probabilité donnée",
};
const typeWord = b => TYPES[b.type] ?? b.label.toLowerCase();
const paramWord = (b, p) => PARAMS[b.type]?.[p.name] ?? p.label.toLowerCase();
const choiceWord = (b, k, label) => CHOICES[b.type]?.[k] ?? label;
const open = p => !["matrix", "drawing", "lines"].includes(p.kind);      // se modifient dans le bloc

// Une ligne par bloc : nom (réglage=défaut) entrees : précision.
function catalogText(blocks) {
  return Object.values(blocks).filter(b => !b.old).map(b => {
    const params = b.params.filter(p => open(p) && p.name !== "dim").map(p => `${paramWord(b, p)}=${p.kind === "choice" ? p.choices.map(([k, l]) => choiceWord(b, k, l)).join("|") : p.default}`);
    const ins = b.variadic ? " entrees: plusieurs" : b.inputs.length ? ` entrees: ${b.inputs.map(p => p.name).join(", ")}` : "";
    return `${typeWord(b)}${params.length ? ` (${params.join(", ")})` : ""}${ins}${HINTS[b.type] ? ` — ${HINTS[b.type]}` : ""}`;
  }).join("\n");
}

export function instructions(blocks) {
  return `Tu construis un projet de probabilités fait de blocs reliés. La personne dicte en français. Réponds en JSON.
Soit {"actions":[...]} pour modifier le projet, soit {"reponse":"..."} si la demande est trop vague pour choisir un bloc.

Blocs disponibles, avec leurs réglages par défaut :
${catalogText(blocks)}

Règles :
- Un bloc s'écrit {"type":..., "params":{...}, "entrees":[...]}. "entrees" contient, dans l'ordre, les blocs dont il dépend : un nouveau bloc emboîté, ou le nom d'un bloc du projet, entre guillemets.
- Commence par la dernière opération demandée, et emboîte dedans ce qu'elle utilise.
- "params" : seulement les valeurs dites par la personne. "nom" : seulement si la personne donne un nom.
- Si la demande parle d'un bloc qui est déjà dans le projet, écris son nom, ne le recrée pas.
- Tu ne calcules jamais : pour une question sur une probabilité, ajoute le bloc comparer.
- Plusieurs fois la même loi (« deux dés », « 8 gaussiennes ») : un seul bloc répéter, avec garder. Des lois différentes : somme, maximum…

Exemples :
Demande : ajoute une loi normale de moyenne 5 et d'écart-type 2 appelée Taille
{"actions":[{"action":"ajouter","bloc":{"type":"normale","nom":"Taille","params":{"moyenne":5,"écart-type":2}}}]}
Demande : une uniforme entre 0 et 4 plus une loi de Poisson de moyenne 7
{"actions":[{"action":"ajouter","bloc":{"type":"somme","entrees":[{"type":"uniforme","params":{"minimum":0,"maximum":4}},{"type":"poisson","params":{"moyenne":7}}]}}]}
Demande : le minimum de 5 dés à 8 faces
{"actions":[{"action":"ajouter","bloc":{"type":"répéter","params":{"tirages":5,"garder":"minimum"},"entrees":[{"type":"dé","params":{"faces":8}}]}}]}
Demande : la somme de 3 exponentielles, est-ce qu'elle dépasse 2
{"actions":[{"action":"ajouter","bloc":{"type":"comparer","params":{"test":">","valeur":2},"entrees":[{"type":"répéter","params":{"tirages":3,"garder":"somme"},"entrees":[{"type":"exponentielle"}]}]}}]}
Demande : lance 6 dés et garde les 2 plus grands
{"actions":[{"action":"ajouter","bloc":{"type":"répéter","params":{"tirages":6,"garder":"les k plus grands","k":2},"entrees":[{"type":"dé"}]}}]}
Demande : la durée plus une exponentielle
{"actions":[{"action":"ajouter","bloc":{"type":"somme","entrees":["Durée",{"type":"exponentielle"}]}}]}
Demande : est-ce que la taille est inférieure au poids
{"actions":[{"action":"ajouter","bloc":{"type":"comparer","params":{"test":"<"},"entrees":["Taille","Poids"]}}]}
Demande : multiplie la durée par 3
{"actions":[{"action":"ajouter","bloc":{"type":"multiplier et ajouter","params":{"facteur":3},"entrees":["Durée"]}}]}
Demande : un bruit complexe puis son module
{"actions":[{"action":"ajouter","bloc":{"type":"fonction","params":{"fonction":"module"},"entrees":[{"type":"gaussienne complexe"}]}}]}
Demande : mets la taille sous une racine
{"actions":[{"action":"ajouter","bloc":{"type":"fonction","params":{"fonction":"racine"},"entrees":["Taille"]}}]}
Demande : mets l'écart-type de la taille à 3
{"actions":[{"action":"regler","bloc":"Taille","params":{"écart-type":3}}]}
Demande : branche la taille sur le bilan et appelle la durée Temps
{"actions":[{"action":"relier","de":"Taille","vers":"Bilan"},{"action":"renommer","bloc":"Durée","nom":"Temps"}]}
Demande : retire le bilan
{"actions":[{"action":"supprimer","bloc":"Bilan"}]}
Demande : ajoute une loi
{"reponse":"Quelle loi veux-tu : normale, uniforme, exponentielle, un dé ?"}`;
}

// La dictée entend souvent « un des » pour « un dé ».
export const question = (text, project) => `Projet actuel :\n${project}\n\nDemande : ${text.replace(/(?<=\bun )(des|dès|de)(?= à \d|$|,)/gi, "dé")}`;

/** Grammaire imposée au modèle : il ne peut écrire que des types, des réglages et des blocs existants (`nodes`).
 *  Une grammaire plutôt qu'un schéma JSON : avec tous les blocs, WebLLM n'arrive pas à compiler le schéma. */
export function grammar(blocks, nodes) {
  const lit = JSON.stringify, key = k => lit(`"${k}":`), all = Object.values(blocks).filter(b => !b.old).map((b, i) => [b, `b${i}`]), rule = new Map(all.map(([b, name]) => [b.type, name])), rules = [];
  const any = list => list.join(" | ");
  // Un petit modèle peut se répéter sans fin : listes bornées. (« {1,6} » serait très lent à compiler.)
  const upTo = (one, n) => n > 1 ? `${one} ("," ${upTo(one, n - 1)})?` : one;
  const set = b => { const p = `${rule.get(b.type)}p`; return `"{" ${p} ("," ${p})* "}"`; };
  for (const [b, name] of all) {
    const params = b.params.filter(open), n = b.inputs.length;
    const value = p => p.kind === "choice" ? `(${any(p.choices.map(([k, l]) => lit(JSON.stringify(choiceWord(b, k, l)))))})` : p.kind === "text" || p.kind === "formula" ? "str" : "val";
    if (params.length) rules.push(`${name}p ::= ${any(params.map(p => `${key(paramWord(b, p))} ${value(p)}`))}`);
    const ins = b.variadic ? "many" : n ? `in${' ("," in'.repeat(n - 1)}${")?".repeat(n - 1)}` : "";
    rules.push(`${name} ::= "{\\"type\\":" (${any([typeWord(b), ...SYNONYMS[b.type] ?? []].map(w => lit(JSON.stringify(w))))}) (${lit(',"nom":')} str)?${params.length ? ` (${lit(',"params":')} ${set(b)})?` : ""}${n ? ` ${lit(',"entrees":[')} ${ins} "]"` : ""} "}"`);
  }
  const act = (name, ...rest) => `${lit(`{"action":"${name}",`)} ${rest.join(' "," ')} "}"`, names = list => any(list.map(n => lit(JSON.stringify(n.name))));
  const fed = nodes.filter(n => blocks[n.type].inputs.length), tuned = nodes.filter(n => blocks[n.type].params.some(open));
  const id = k => `${key(k)} id`, to = `${key("vers")} fed`;
  return [
    `root ::= ${lit('{"actions":[')} ${upTo("action", 6)} "]}" | ${lit('{"reponse":')} str "}"`,
    `action ::= ${any([act("ajouter", `${key("bloc")} bloc`), act("variable", `${key("nom")} str`, `${key("valeur")} num`),
      ...(tuned.length ? [`${lit('{"action":"regler","bloc":')} (${any(tuned.map(n => `${lit(`${JSON.stringify(n.name)},"params":`)} ${set(blocks[n.type])}`))}) "}"`] : []),
      ...(fed.length ? [act("relier", id("de"), to), act("delier", id("de"), to)] : []),
      ...(nodes.length ? [act("renommer", id("bloc"), `${key("nom")} str`), act("supprimer", id("bloc"))] : [])])}`,
    `many ::= in "," ${upTo("in", 11)}`, `bloc ::= ${any(all.map(([, name]) => name))}`,
    ...(nodes.length ? ["in ::= id | bloc", `id ::= ${names(nodes)}`] : ["in ::= bloc"]), ...(fed.length ? [`fed ::= ${names(fed)}`] : []),
    'str ::= "\\"" [^"\\\\\\n]+ "\\""', 'expr ::= "\\"" [a-zA-Z(] [a-zA-Z0-9_ .+*/()-]* "\\""', 'num ::= "-"? [0-9]+ ("." [0-9]+)?', "val ::= num | expr", ...rules].join("\n");
}

export function projectText(graph, blocks, results = {}, selected = null) {
  const short = x => typeof x === "number" ? +x.toPrecision(4) : x;
  const name = id => graph.nodes.find(n => n.id === id)?.name;
  const line = n => {
    const r = results[n.id], b = blocks[n.type], params = b.params.filter(p => open(p) && JSON.stringify(n.params[p.name]) !== JSON.stringify(p.default))
      .map(p => `${paramWord(b, p)} ${p.kind === "choice" ? choiceWord(b, n.params[p.name], p.choices.find(([k]) => k === n.params[p.name])?.[1]) : n.params[p.name]}`);
    const wires = graph.edges.filter(e => e.to === n.id).map(e => `${b.variadic ? "entrée" : "entrée " + b.inputs[e.port]?.name} = ${name(e.from)}`);
    const value = !r ? "" : r.error ? `erreur : ${r.error}` : typeof r.mean === "number" ? `moyenne ${short(r.mean)}, écart-type ${short(r.std)}` : "";
    return [`${JSON.stringify(n.name)} : ${typeWord(b)}`, ...params, ...wires, value].filter(Boolean).join(" | ");
  };
  return [...graph.nodes.map(line), ...graph.variables.map(v => `variable ${v.name} = ${v.value}`),
    graph.nodes.length ? "" : "Aucun bloc pour l'instant.", name(selected) ? `Bloc sélectionné : ${name(selected)}` : ""].filter(Boolean).join("\n");
}

const no = text => { throw new Error(text); };

/** Applique les actions à une copie du projet : tout, ou rien si l'une est impossible. Rend { graph, last, text }. */
export function apply(actions, before, blocks) {
  const graph = structuredClone(before), fresh = [], done = [];
  let last = null;
  const find = key => {
    const k = String(key ?? "").trim(), same = n => n.name.toLowerCase() === k.toLowerCase();
    const named = graph.nodes.filter(same);
    return graph.nodes.find(n => n.name === k) ?? graph.nodes.find(n => n.id === k) ?? (named.length === 1 ? named[0] : no(`Bloc introuvable : « ${k} ».`));
  };
  const freeName = (base, except) => {
    let name = base, i = 2;
    while (graph.nodes.some(n => n !== except && n.name === name)) name = `${base} ${i++}`;
    return name;
  };
  const label = s => String(s ?? "").replace(/\s+/g, " ").trim().slice(0, 60);
  function settings(b, params) {
    const out = {};
    for (const [key, raw] of Object.entries(params ?? {})) {
      const p = b.params.find(p => p.name === key || paramWord(b, p) === key) ?? no(`« ${b.label} » n'a pas de réglage « ${key} ». Réglages : ${b.params.map(p => paramWord(b, p)).join(", ") || "aucun"}.`);
      if (!open(p)) no(`« ${p.label} » se modifie dans le bloc.`);
      let v = raw;
      if (p.kind === "choice") {
        v = (p.choices.find(([k, l]) => k === raw || choiceWord(b, k, l) === raw) ?? no(`« ${key} » vaut un de : ${p.choices.map(([k, l]) => choiceWord(b, k, l)).join(", ")}.`))[0];
      } else if (p.kind === "text" || p.kind === "formula") v = String(v).slice(0, 2000);
      else {
        if (typeof v === "string") v = v.trim() !== "" && Number.isFinite(+v.replace(",", ".")) ? +v.replace(",", ".") : v.trim();
        if (typeof v === "string" ? !/^[\p{L}\d_ .+\-*/^()]{1,80}$/u.test(v) : !Number.isFinite(v)) no(`Valeur refusée pour « ${key} ».`);
        if (typeof v === "number" && (p.min != null && v < p.min || p.max != null && v > p.max)) no(`« ${key} » doit être entre ${p.min ?? "−∞"} et ${p.max ?? "+∞"}.`);
        if (typeof v === "number" && p.kind === "int" && !Number.isInteger(v)) no(`« ${key} » doit être un entier.`);
      }
      out[p.name] = v;
    }
    return out;
  }
  // « (moyenne 2, écart-type 3) » : pour vérifier d'un coup d'œil, ou à l'oreille, ce qui a été compris.
  const told = (b, params) => {
    const list = Object.entries(settings(b, params)).map(([k, v]) => {
      const p = b.params.find(p => p.name === k), choice = p.choices?.find(([c]) => c === v)?.[1];
      return choice ?? `${p.label.toLowerCase()} ${String(v).replace(".", ",")}`;
    });
    return list.length ? ` (${list.join(", ")})` : "";
  };
  const reaches = (from, to) => from === to || graph.edges.some(e => e.from === from && reaches(e.to, to));

  function wire(from, to, port) {
    const b = blocks[to.type];
    if (!b.inputs[port]) no(`« ${to.name} » n'a pas d'entrée ${port}.`);
    if (reaches(to.id, from.id)) no("Ce fil créerait une boucle.");
    graph.edges = graph.edges.filter(e => e.to !== to.id || (b.variadic ? e.from !== from.id : e.port !== port));
    graph.edges.push({ from: from.id, to: to.id, port });
  }

  // Un bloc et, emboîtés dedans, ceux dont il dépend.
  function build(spec, depth = 0) {
    const b = Object.values(blocks).find(b => b.type === spec?.type || typeWord(b) === spec?.type || SYNONYMS[b.type]?.includes(spec?.type)) ?? no(`Type de bloc inconnu : « ${spec?.type} ».`);
    if (depth > 20 || fresh.length > 60) no("C'est trop de blocs d'un coup.");
    const ins = Array.isArray(spec.entrees) ? spec.entrees : [];
    if (!b.variadic && ins.length > b.inputs.length) no(`« ${b.label} » prend ${b.inputs.length} entrée(s), pas ${ins.length}.`);
    const from = ins.map(x => typeof x === "string" ? find(x) : build(x, depth + 1));
    const id = "n" + (1 + Math.max(0, ...[...before.nodes, ...graph.nodes].map(n => +n.id.slice(1) || 0)));
    const defaults = Object.fromEntries(b.params.map(p => [p.name, structuredClone(p.default)]));
    const n = { id, type: b.type, name: freeName(label(spec.nom) || b.label), x: 0, y: 0, params: { ...defaults, ...settings(b, spec.params) } };
    graph.nodes.push(n); fresh.push(n);
    done.push([`« ${n.name} »${told(b, spec.params)}`]);
    from.forEach((f, i) => wire(f, n, b.variadic ? 0 : i));
    return n;
  }

  for (const a of actions) {
    if (a?.action === "ajouter") {
      last = build(a.bloc).id;
    } else if (a?.action === "relier") {
      const from = find(a.de), to = find(a.vers), b = blocks[to.type];
      const free = b.inputs.findIndex((_, i) => !graph.edges.some(e => e.to === to.id && e.port === i));
      wire(from, to, b.variadic ? 0 : a.entree ?? Math.max(free, 0)); last = to.id;
      done.push(`je relie « ${from.name} » à « ${to.name} »`);
    } else if (a?.action === "delier") {
      const from = find(a.de), to = find(a.vers);
      graph.edges = graph.edges.filter(e => e.from !== from.id || e.to !== to.id);
      done.push(`je retire le fil entre « ${from.name} » et « ${to.name} »`);
    } else if (a?.action === "regler") {
      const n = find(a.bloc); Object.assign(n.params, settings(blocks[n.type], a.params)); last = n.id;
      done.push(`je règle « ${n.name} »${told(blocks[n.type], a.params)}`);
    } else if (a?.action === "renommer") {
      const n = find(a.bloc), old = n.name;
      n.name = freeName(label(a.nom) || no("Nom vide."), n); last = n.id;
      done.push(`« ${old} » s'appelle maintenant « ${n.name} »`);
    } else if (a?.action === "supprimer") {
      const { id, name } = find(a.bloc);
      done.push(`je supprime « ${name} »`);
      graph.nodes = graph.nodes.filter(n => n.id !== id); graph.edges = graph.edges.filter(e => e.from !== id && e.to !== id);
      if (last === id) last = null;
    } else if (a?.action === "variable") {
      const name = String(a.nom ?? ""), value = +a.valeur, v = graph.variables.find(v => v.name === name);
      if (!/^\p{L}[\p{L}\d_]*$/u.test(name) || !Number.isFinite(value)) no(`Variable refusée : « ${name} ».`);
      if (v) v.value = value; else graph.variables.push({ name, value });
      done.push(`${name} vaut ${String(value).replace(".", ",")}`);
    } else no(`Action inconnue : « ${a?.action} ».`);
  }
  place(graph, fresh.filter(n => graph.nodes.includes(n)));
  // Le résumé est écrit d'après ce qui a été fait, pas par le modèle.
  const and = list => list.length > 1 ? list.slice(0, -1).join(", ") + " et " + list.at(-1) : list[0];
  const added = done.filter(Array.isArray).flat(), text = [...(added.length ? ["j'ajoute " + and(added)] : []), ...done.filter(d => !Array.isArray(d))].join(", ");
  return { graph, last, text: text && text[0].toUpperCase() + text.slice(1) + "." };
}

// Chaque nouveau bloc va à droite de ses entrées, à une hauteur libre.
const W = 300, H = 400;
function place(graph, fresh) {
  const waiting = new Set(fresh), placed = n => !waiting.has(n);
  const old = graph.nodes.filter(placed), left = old.length ? Math.min(...old.map(n => n.x)) : 40, top = old.length ? Math.min(...old.map(n => n.y)) : 40;
  const inputs = n => graph.edges.filter(e => e.to === n.id).map(e => graph.nodes.find(m => m.id === e.from));
  while (waiting.size) {
    const n = [...waiting].find(n => inputs(n).every(placed)), from = inputs(n);
    n.x = from.length ? Math.max(...from.map(m => m.x)) + W : left;
    n.y = from.length ? Math.round(from.reduce((s, m) => s + m.y, 0) / from.length) : top;
    for (let hit; hit = graph.nodes.find(m => m !== n && placed(m) && Math.abs(m.x - n.x) < W - 20 && Math.abs(m.y - n.y) < H - 20);) n.y = hit.y + H;
    waiting.delete(n);
  }
}
