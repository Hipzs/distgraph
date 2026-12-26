// Blocs composés : fabriquer un bloc avec d'autres, tenir ses ports à jour, le mettre en librairie, partager par lien.
// Aucun accès à la page ici : testé par tests/test_composite_js.py. Le calcul est dans composite.py.
export const PREFIX = "bloc:";
export const isCustom = type => String(type).startsWith(PREFIX);
export const newId = () => PREFIX + Array.from(crypto.getRandomValues(new Uint8Array(8)), b => (b % 36).toString(36)).join("");
const nextNode = nodes => 1 + Math.max(0, ...nodes.map(n => +n.id.slice(1) || 0));
const IDENT = /[A-Za-z]\w*/g;
const names = v => typeof v === "string" ? v.match(IDENT) ?? [] : [];

/** Ce que la palette et le graphe doivent savoir d'un bloc composé : même forme que le catalogue. */
export function describe(id, d) {
  const name = i => d.nodes.find(n => n.id === i)?.name ?? "?";
  const outputs = d.outputs.map(name);
  return { type: id, label: d.label, group: "Mes blocs", help: d.help || "Bloc composé.", law: null, custom: true, variadic: false, fallback: {},
    inputs: d.inputs.map(i => ({ name: name(i), accepts: "réel ou complexe" })), output: outputs[0] ?? "", outputs,
    params: d.variables.map(v => ({ name: v.name, label: v.name, default: v.value, kind: "float", min: null, max: null, choices: [] })) };
}

/** Les blocs composés dont dépend une liste de blocs, y compris à l'intérieur les uns des autres. */
export function closure(nodes, custom) {
  const found = new Set(), visit = list => list.forEach(n => { if (isCustom(n.type) && custom[n.type] && !found.has(n.type)) { found.add(n.type); visit(custom[n.type].nodes); } });
  visit(nodes);
  return Object.fromEntries([...found].map(id => [id, custom[id]]));
}

/** Ce dont dépend le résultat de chaque bloc : ses réglages, les variables qu'il lit, et tout ce qui est branché avant lui.
 *  Deux textes égaux = même résultat, donc rien à recalculer. La place et le nom du bloc ne comptent pas. */
export function causes(graph, custom) {
  const values = Object.fromEntries(graph.variables.map(v => [v.name, v.value])), done = {};
  const of = id => {
    if (id in done) return done[id];
    done[id] = "boucle";
    const n = graph.nodes.find(n => n.id === id);
    if (!n) return done[id] = "";
    const read = [...new Set(Object.values(n.params).flatMap(names))].filter(k => k in values).map(k => [k, values[k]]);
    const before = graph.edges.filter(e => e.to === id).map(e => [e.port, e.out ?? 0, of(e.from)]).sort((a, b) => a[0] - b[0]);
    // Empreinte courte : sans elle, le texte doublerait à chaque étage du graphe.
    return done[id] = print(JSON.stringify([n.type, n.params, read, isCustom(n.type) ? closure([n], custom) : 0, before]));
  };
  graph.nodes.forEach(n => of(n.id));
  return done;
}
function print(text) {
  let a = 0x811c9dc5, b = 0x1b873593;
  for (let i = 0; i < text.length; i++) { const c = text.charCodeAt(i); a = Math.imul(a ^ c, 0x01000193); b = Math.imul(b ^ c, 0x85ebca6b) + i | 0; }
  return `${a >>> 0}.${b >>> 0}`;
}

/** Réunit des blocs en un seul. Rend { graph, definition, id, node } sans modifier `graph` ; le résultat du calcul reste le même. */
export function group(graph, ids, blocks, results, label, help = "") {
  const inside = new Set(ids), nodes = structuredClone(graph.nodes.filter(n => inside.has(n.id)));
  const at = e => e.from + ":" + (e.out ?? 0), find = id => graph.nodes.find(n => n.id === id);
  const crossing = graph.edges.filter(e => !inside.has(e.from) && inside.has(e.to)).sort((a, b) => find(a.to).y - find(b.to).y || a.port - b.port);
  const edges = structuredClone(graph.edges.filter(e => inside.has(e.from) && inside.has(e.to)));
  const left = Math.min(...nodes.map(n => n.x)), right = Math.max(...nodes.map(n => n.x)), top = Math.min(...nodes.map(n => n.y));
  let next = nextNode(nodes);
  const used = new Set(nodes.map(n => n.name));
  const add = (type, name, x, k, params) => {
    let free = name, i = 2;
    while (used.has(free)) free = `${name} ${i++}`;
    used.add(free);
    const n = { id: "n" + next++, type, name: free, x, y: top + 330 * k, params };
    nodes.push(n);
    return n.id;
  };
  const title = (id, out) => { const n = find(id), names = blocks[n.type]?.outputs; return out && names ? `${n.name} ${names[out]}` : n.name; };

  // Une entrée par source extérieure, même si elle sert plusieurs fois : c'est bien le même tirage.
  const sources = [...new Set(crossing.map(at))], inputs = sources.map((key, k) => {
    const e = crossing.find(e => at(e) === key), r = results[e.out ? key : e.from];
    return add("input", title(e.from, e.out), left - 310, k, { trial: r?.complex ? "complex" : "normal" });
  });
  for (const e of crossing) edges.push({ from: inputs[sources.indexOf(at(e))], to: e.to, port: e.port });
  // Une sortie par bloc utilisé dehors ; à défaut, les blocs au bout de la chaîne.
  const leaving = graph.edges.filter(e => inside.has(e.from) && !inside.has(e.to));
  let ends = [...new Set(leaving.map(at))];
  if (!ends.length) ends = graph.nodes.filter(n => inside.has(n.id) && !graph.edges.some(e => e.from === n.id)).flatMap(n => (blocks[n.type]?.outputs ?? [0]).map((_, k) => `${n.id}:${k}`));
  ends.sort((a, b) => find(a.split(":")[0]).y - find(b.split(":")[0]).y);
  const outputs = ends.map((key, k) => {
    const [from, out] = key.split(":"), id = add("output", ends.length > 1 ? `${title(from, +out)} (sortie)` : "Sortie", right + 310, k, {});
    edges.push({ from, ...(+out ? { out: +out } : {}), to: id, port: 0 });
    return id;
  });

  // Les variables du projet qui servent dedans deviennent les réglages du bloc.
  const wanted = new Set(nodes.flatMap(n => Object.entries(n.params).filter(([k]) => ["int", "float", "formula"].includes(blocks[n.type]?.params.find(p => p.name === k)?.kind)).flatMap(([, v]) => names(v))));
  const variables = structuredClone(graph.variables.filter(v => wanted.has(v.name)));
  const type = newId(), id = "n" + nextNode(graph.nodes), mid = k => Math.round(graph.nodes.filter(n => inside.has(n.id)).reduce((s, n) => s + n[k], 0) / inside.size);
  let name = label, i = 2;
  while (graph.nodes.some(n => !inside.has(n.id) && n.name === name)) name = `${label} ${i++}`;
  const node = { id, type, name, x: mid("x"), y: mid("y"), params: Object.fromEntries(variables.map(v => [v.name, v.name])) };
  const outer = [...graph.edges.filter(e => !inside.has(e.from) && !inside.has(e.to)),
    ...sources.map((key, k) => { const e = crossing.find(e => at(e) === key); return { from: e.from, ...(e.out ? { out: e.out } : {}), to: id, port: k }; }),
    ...leaving.map(e => { const out = ends.indexOf(at(e)); return { from: id, ...(out ? { out } : {}), to: e.to, port: e.port }; })];
  return { graph: { ...graph, nodes: [...graph.nodes.filter(n => !inside.has(n.id)), node], edges: outer }, definition: { label, help, nodes, edges, variables, inputs, outputs }, id: type, node: id };
}

/** Un bloc neuf, avec une entrée et une sortie. */
export const blank = (label, help) => ({ label, help, variables: [], edges: [], inputs: ["n1"], outputs: ["n2"],
  nodes: [{ id: "n1", type: "input", name: "Entrée", x: 40, y: 40, params: { trial: "normal" } }, { id: "n2", type: "output", name: "Sortie", x: 660, y: 40, params: {} }] });

/** Les ports suivent les blocs « Entrée » et « Sortie », de haut en bas ; les fils déjà branchés sur le bloc suivent. */
export function refreshPorts(root, id) {
  const d = root.custom[id], order = type => d.nodes.filter(n => n.type === type).sort((a, b) => a.y - b.y || a.x - b.x).map(n => n.id);
  const ins = order("input"), outs = order("output");
  if (String(ins) === String(d.inputs) && String(outs) === String(d.outputs)) return;
  for (const g of [root, ...Object.values(root.custom)]) {
    const mine = new Set(g.nodes.filter(n => n.type === id).map(n => n.id));
    if (!mine.size) continue;
    g.edges = g.edges.map(e => {
      const to = { ...e };
      if (mine.has(e.to)) to.port = ins.indexOf(d.inputs[e.port]);
      if (mine.has(e.from)) { const out = outs.indexOf(d.outputs[e.out ?? 0]); delete to.out; if (out) to.out = out; }
      return to;
    }).filter(e => e.port >= 0 && (e.out ?? 0) >= 0);
  }
  d.inputs = ins; d.outputs = outs;
}

/** Renommer un réglage : les blocs déjà posés gardent leur valeur. */
export function renameSetting(root, id, from, to) {
  for (const g of [root, ...Object.values(root.custom)]) for (const n of g.nodes) if (n.type === id && from in n.params) { n.params[to] = n.params[from]; delete n.params[from]; }
}

/** Ce qu'il faut garder en librairie pour reposer le bloc dans n'importe quel projet. */
export function bundle(id, custom, matrices) {
  const all = closure([{ type: id }], custom), refs = Object.values(all).flatMap(d => d.nodes.map(n => n.params.cov?.ref)).filter(k => matrices[k]);
  return structuredClone({ id, custom: all, matrices: Object.fromEntries(refs.map(k => [k, matrices[k]])) });
}
/** Ajoute un bloc de la librairie au projet. Une définition différente sous le même nom de code n'est jamais écrasée. */
export function bring(pack, custom, matrices) {
  return merge(pack, custom, matrices)[pack.id] ?? pack.id;
}
/** Ajoute des définitions à un projet ; en cas de conflit elles prennent de nouveaux identifiants, donnés par la réponse. */
export function merge(pack, custom, matrices) {
  let text = JSON.stringify(pack.custom);
  const to = {}, clash = Object.keys(pack.custom).some(k => custom[k] && JSON.stringify(custom[k]) !== JSON.stringify(pack.custom[k]));
  if (clash) for (const k of Object.keys(pack.custom)) text = text.replaceAll(JSON.stringify(k), JSON.stringify(to[k] = newId()));
  Object.assign(custom, JSON.parse(text)); Object.assign(matrices, pack.matrices);
  return to;
}
export function clean(g, known) {
  const part = d => {
    if (!Array.isArray(d?.nodes)) throw new Error("projet illisible");
    const ids = new Set();
    for (const n of d.nodes) {
      if (typeof n?.id !== "string" || !/^[\w-]{1,40}$/.test(n.id) || ids.has(n.id) || !(Object.hasOwn(known, n.type) || isCustom(n.type) && Object.hasOwn(g.custom ?? {}, n.type))) throw new Error("bloc inconnu");
      ids.add(n.id); n.name = String(n.name ?? n.type); n.params ??= {};
    }
    const edges = (d.edges ?? []).filter(e => ids.has(e.from) && ids.has(e.to));
    return { nodes: d.nodes, edges, variables: (d.variables ?? []).map(v => ({ name: String(v.name), value: +v.value, ...(+v.spread > 0 ? { spread: +v.spread } : {}), ...(typeof v.unit === "string" && v.unit.length <= 20 ? { unit: v.unit } : {}) })) };
  };
  const custom = Object.fromEntries(Object.entries(g.custom ?? {}).map(([id, d]) => {
    if (!/^bloc:[a-z0-9]{1,20}$/.test(id)) throw new Error("bloc inconnu");
    const p = part(d), only = (list, type) => (list ?? []).filter(i => p.nodes.some(n => n.id === i && n.type === type));
    return [id, { label: String(d.label ?? "Bloc"), help: String(d.help ?? ""), ...p, inputs: only(d.inputs, "input"), outputs: only(d.outputs, "output") }];
  }));
  // Ce qui étudie le projet : scénarios, recherche du meilleur réglage, graine et nombre de tirages.
  const extra = {}, scenarios = (Array.isArray(g.scenarios) ? g.scenarios : []).slice(0, 8).map(s => ({ name: String(s?.name ?? "Scénario"), values: Object.fromEntries(Object.entries(s?.values ?? {}).filter(([, v]) => Number.isFinite(+v)).map(([k, v]) => [k, +v])) }));
  if (scenarios.length) extra.scenarios = scenarios;
  if (Array.isArray(g.search?.knobs) && typeof g.search.goal === "object" && g.search.goal) extra.search = { knobs: g.search.knobs.slice(0, 3).map(k => ({ name: String(k?.name), from: +k?.from, to: +k?.to })), goal: g.search.goal, limit: g.search.limit ?? null };
  if (Number.isInteger(g.seed) && g.seed > 0) extra.seed = g.seed;
  if (Number.isInteger(g.draws) && g.draws >= 10000 && g.draws <= 2000000) extra.draws = g.draws;
  return { ...part(g), ...extra, custom };
}

// --- partage : tout le projet, compressé, dans l'adresse -----------------------------
const pipe = async (bytes, through) => new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(through)).arrayBuffer());
export async function pack(project) {
  const bytes = await pipe(new TextEncoder().encode(JSON.stringify(project)), new CompressionStream("deflate-raw"));
  let text = "";
  for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}
export async function unpack(text) {
  const bytes = Uint8Array.from(atob(text.replace(/-/g, "+").replace(/_/g, "/")), c => c.charCodeAt(0));
  return JSON.parse(new TextDecoder().decode(await pipe(bytes, new DecompressionStream("deflate-raw"))));
}
