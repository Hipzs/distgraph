// Comprend une phrase en français (« la somme de deux dés à 6 faces ») et la traduit en actions
// sur le graphe. Aucun accès à la page ici : testé par tests/test_voice.py.
//
// Après `clean`, les mots sont sans accent ni majuscule, « à » s'écrit @, « dé » dice, et les
// contractions sont ouvertes : du = de le, au = @ le, d' = de.

const NUMBERS = { zero: 0, deux: 2, trois: 3, quatre: 4, cinq: 5, six: 6, sept: 7, huit: 8, neuf: 9, dix: 10, onze: 11, douze: 12, treize: 13, quatorze: 14, quinze: 15, seize: 16, vingt: 20, trente: 30, quarante: 40, cinquante: 50, soixante: 60, cent: 100, mille: 1000 };
const OPEN = { "à": "@", au: "@ le", aux: "@ les", du: "de le", des: "de les", "dé": "dice", "dés": "dice", dice: "dice", dices: "dice" };
const plain = s => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "");

export function clean(text) {
  let t = text.toLowerCase().normalize("NFC").replace(/[’']/g, "' ").replace(/(\d)\s*,\s*(\d)/g, "$1.$2").replace(/(\d)\s*%/g, "$1 %")
    .replace(/[,;:!?()«»"]/g, " , ").replace(/\.(?!\d)/g, " , ").replace(/(\p{L})-(?=\p{L})/gu, "$1 ").replace(/−/g, "-");
  // La dictée confond « un dé » avec « un des », « un dès » ou « un D ».
  t = t.replace(/(^|\s)(un|\d+|deux|trois|quatre|cinq|six)\s+(?:des|dès|de|d)(?=\s+(?:à|a)\s+\S+\s+faces|\s*$|\s*,|\s+(?:appelé|nommé|et|puis)\b)/g, "$1$2 dé");
  t = t.replace(/(^|\s)d(\d+)(?=\s|$)/g, "$1dé à $2 faces");
  t = t.split(/\s+/).filter(Boolean).map(w => w === "d'" ? "de" : w === "l'" ? "le" : w === "s'" ? "se" : w === "qu'" ? "que" : OPEN[w] ?? plain(w)).map(w => NUMBERS[w] ?? w).join(" ");
  t = t.replace(/(?<=^| )(\d+) virgule (\d+)/g, "$1.$2").replace(/(?<=^| )moins (?=\d)/g, "-").replace(/ pour cent(?= |$)/g, " %");
  t = t.replace(/(-?[\d.]+) (?:puissance|exposant) (-?\d+)/g, (_, a, b) => String(+(+a) ** +b)).replace(/(?<=^| )(\d+) ?\/ ?(\d+)(?= |$)/g, (_, a, b) => String(a / b));
  return t.replace(/(?<=^| )un demi(?= |$)/g, "0.5").replace(/(?<=^| )un tiers(?= |$)/g, String(1 / 3)).replace(/(?<=^| )un quart(?= |$)/g, "0.25").trim();
}

export class NotUnderstood extends Error {}
const fail = text => { throw new NotUnderstood(text); };
const word = (s, flags = "") => new RegExp(`(?<=^| )(?:${s})(?= |$)`, flags);

// Mots qui désignent un bloc : [type, motif, réglages imposés]. Le plus à gauche gagne, puis le plus long.
const HEADS = [
  ["die", "dice"], ["table", "table(?: de valeurs)?"], ["constant", "constantes?"], ["bernoulli", "bernoulli|oui (?:ou )?non|pile ou face"],
  ["binomial", "(?:loi )?binomiales?"], ["poisson", "(?:loi (?:de )?)?poisson"], ["lognormal", "log ?normales?"],
  ["complex_normal", "(?:bruits? )?(?:gaussien(?:ne)?s?|normales?) (?:centree? )?complexes?(?: centree?s?)?|(?:loi )?normale complexe|bruits? complexes?(?: gaussiens?)?"],
  ["normal", "(?:loi )?normales?|(?:bruits? |loi )?gaussien(?:ne)?s?"],
  ["modulus", "(?:signal (?:de |@ )?)?modules? constants?|signal d?e? ?amplitude constante"], ["uniform", "(?:loi )?uniformes?"],
  ["exponential", "(?:loi )?exponentielles?"], ["gamma", "(?:loi )?gammas?"], ["beta", "(?:loi )?betas?"],
  ["vector", "vecteurs?(?: gaussiens?)?(?: complexes?| reels?)?"], ["component", "elements?|composantes?"],
  ["max", "maximums?|max|plus grande? (?:valeur )?(?=de|entre)"], ["min", "minimums?|min|plus petite? (?:valeur )?(?=de|entre)"],
  ["add", "sommes?|addition"], ["mul", "produits?|multiplication"], ["sub", "differences?|soustraction"], ["div", "quotients?|division|rapport"],
  ["apply", "modules? (?:au )?carres?|modules? @ le carre|puissance", { f: "abs2" }], ["apply", "modules?|valeur absolue", { f: "abs" }], ["apply", "parties? reelles?", { f: "real" }],
  ["apply", "parties? imaginaires?", { f: "imag" }], ["apply", "phase", { f: "phase" }], ["apply", "carre", { f: "square" }], ["apply", "racine(?: carree)?", { f: "sqrt" }],
  ["apply", "logarithme|log", { f: "log" }], ["apply", "arrondi inferieur", { f: "floor" }], ["apply", "arrondi superieur", { f: "ceil" }], ["apply", "arrondi", { f: "round" }],
  ["db", "decibels?|db"], ["fresh", "nouveau tirage"], ["mixture", "melange"], ["threshold", "seuil"], ["detect", "(?:test de )?detection"],
  ["compare", "comparaison|comparateur"], ["where", "si sinon"], ["repeat", "repetition"], ["reduce", "resume(?: de le vecteur)?"],
].map(([type, pattern, preset = {}]) => ({ type, preset, re: word(pattern) }));

// Réglages : mots qui annoncent la valeur ; « ~ » marque la place d'une valeur dite avant le mot.
const DIM = { dim: "dimensions?|taille|~ (?:elements|composantes|dimensions)" };
const SETTINGS = {
  die: { sides: "~ faces|faces", ...DIM }, constant: { value: "valeur|constantes?|egale?|vaut" }, bernoulli: { p: "probabilite|proba|p", ...DIM },
  binomial: { n: "~ (?:essais|tirages)|essais|n", p: "probabilite|proba|p", ...DIM }, poisson: { lam: "moyenne|parametre|lambda|intensite", ...DIM },
  normal: { mu: "moyenne|esperance|mu|centree? (?:sur|en)", sigma: "ecarts? types?|sigma", variance: "variance", ...DIM },
  complex_normal: { var: "variance(?: totale)?|puissance", re: "moyenne", ...DIM }, modulus: { radius: "module(?: constant)?|amplitude(?: constante)?|rayon", m: "~ phases", ...DIM },
  uniform: { a: "minimum|min|borne basse", b: "maximum|max|borne haute", ...DIM }, exponential: { mean: "moyenne|esperance", ...DIM },
  lognormal: { mu: "moyenne|mu", sigma: "ecarts? types?|sigma", ...DIM }, gamma: { shape: "forme", scale: "echelle", ...DIM }, beta: { a: "alpha", b: "beta", ...DIM },
  vector: { n: DIM.dim, var: "variance", mean: "moyenne" }, component: { i: "elements?(?: numero)?|composantes?(?: numero)?|numero" },
  repeat: { n: "~ (?:fois|tirages)" }, affine: { a: "a", b: "b" }, compare: { value: "valeur" }, mixture: { p: "probabilite|proba" },
  threshold: { p: "probabilite|proba|fausse alarme|pfa|seuil @|@|niveau" }, detect: { pfa: "fausse alarme(?: pfa)?|pfa|probabilite de fausse alarme" }, kth: { k: "rang" },
};
const MANY = { add: "sum", max: "max", min: "min" };
const LINK = "(?: (?:de|@|egale?s?|vaut|est|=|la|le|valeur|fixee?))*";
const COMPARE = [[">=", "(?:est )?(?:superieure?s? ou egale?s? @|plus grande?s? ou egale?s? @|au moins)"], ["<=", "(?:est )?(?:inferieure?s? ou egale?s? @|plus petite?s? ou egale?s? @)"],
  [">", "(?:est )?(?:superieure?s? @|plus grande?s? que|depasse|bat|>)"], ["<", "(?:est )?(?:inferieure?s? @|plus petite?s? que|<)"], ["==", "(?:est )?(?:egale?s? @|=)"]];
const CREATE = "(?:ajoute|ajouter|cree|creer|creez|mets|mettre|met|fais|faire|insere|place|calcule|calculer|prends|donne|lance|je (?:veux|voudrais)(?: ajouter| creer)?)(?: moi)?";
const VERBS = "relie|relier|connecte|connecter|branche|brancher|lie|supprime|supprimer|efface|effacer|enleve|retire|renomme|renommer|appelle|annule|annuler|retablis|retablir|regle|change|changer|modifie|modifier|multiplie|repete|compare|ajoute|cree|mets|calcule|fais|insere|lance";
const CALLED = "(?:qui se appelle|se appelant|appele(?:e|s|es)?|nomme(?:e|s|es)?|du nom de|que je appelle)";
const STOP = "avec|et|puis|,|entre|@ \\S+ faces|de (?:moyenne|variance|ecart|dimension|module|probabilite|parametre|amplitude|forme)";

const strip = t => t.replace(/^(?:(?:de|le|la|les|un|une|bloc|blocs|entre|loi|avec|et|,|sur|en|que|\+)(?: |$))+/, "").replace(/(?: (?:de|le|la|les|un|une|avec|et|,|en|entre))+$/, "").trim();
const capital = s => s && s[0].toUpperCase() + s.slice(1);

export function parse(text, { nodes = [], edges = [], variables = [], selected = null, blocks }) {
  const actions = [], made = [];
  let labels = [];
  const known = () => [...nodes.filter(n => !actions.some(a => a.do === "remove" && a.id === n.id)).map(n => ({ id: n.id, name: n.name })), ...made]
    .map(n => ({ ...n, key: clean(n.name).replace(/ ?, ?/g, " ").trim() })).filter(n => n.key).sort((a, b) => b.key.length - a.key.length);
  const vars = new Map(variables.map(v => [clean(v.name), v.name]));
  const VALUE = `(-?\\d+(?:\\.\\d+)?(?:e-?\\d+)?(?: %)?|une?(?! \\p{L})${vars.size ? "|(?:" + [...vars.keys()].map(v => v.replace(/[^\w]/g, "\\$&")).join("|") + ")(?: @ le carre| carre)?" : ""})`;
  const value = s => {
    if (/^une?$/.test(s)) return 1;
    if (/%$/.test(s)) return +(parseFloat(s) / 100).toPrecision(12);
    if (!Number.isNaN(+s)) return +s;
    const square = / carre$/.test(s), v = vars.get(s.replace(/(?: @ le)? carre$/, ""));
    return square ? v + "^2" : v;
  };
  // Lit un réglage dans la phrase et l'en retire : [texte restant, valeur].
  const read = (t, words) => {
    for (const w of words.split(/\|(?![^(]*\))/)) {
      const before = w.startsWith("~ ");
      const m = t.match(new RegExp(before ? `(?<=^| )${VALUE} (?:${w.slice(2)})(?= |$)` : `(?<=^| )(?:${w})${LINK} ${VALUE}(?= |$)`, "u"));
      if (m) return [(t.slice(0, m.index) + " " + t.slice(m.index + m[0].length)).replace(/ +/g, " ").trim(), value(m[1])];
    }
    return [t, undefined];
  };
  const readAll = (t, type) => {
    const params = {};
    for (const [name, words] of Object.entries(SETTINGS[type] ?? {})) { let v; [t, v] = read(t, words); if (v !== undefined) params[name] = v; }
    if ("variance" in params) { const v = params.variance; delete params.variance; params.sigma = typeof v === "number" ? +Math.sqrt(v).toPrecision(12) : `sqrt(${v})`; }
    return [t, params];
  };
  const nothingLeft = t => {
    const m = t.replace(/§\d+/g, "").match(word("-?\\d+(?:\\.\\d+)?(?: %)?(?: \\S+)?"));
    if (m) fail(`Je n'ai pas compris « ${m[0]} ».`);
  };
  const label = t => {
    const m = t.match(/§(\d+)/);
    return m ? [t.replace(m[0], "").replace(/ +/g, " ").trim(), labels[+m[1]]] : [t, null];
  };
  // Le bloc désigné, s'il existe : par son nom, ou « ce bloc », « le dernier », « ça ».
  const find = (t, whole = true) => {
    const s = strip(t);
    if (word("(?:ce|cette|cet) .*|ca|cela|selection|bloc selectionne|resultat|dernier(?: bloc)?|derniere").test(s) && !known().some(n => n.key === s)) {
      const id = made.at(-1)?.id ?? selected;
      return id ? { id } : fail("Aucun bloc n'est sélectionné.");
    }
    const list = known();
    return list.find(n => n.key === s) ?? list.find(n => n.key.replace(/s$/, "") === s.replace(/s$/, ""))
      ?? (whole ? list.find(n => n.key.length > 4 && near(n.key, s)) : list.find(n => word(n.key.replace(/[^\w @]/g, "\\$&")).test(s))) ?? null;
  };
  const head = t => HEADS.map(h => ({ ...h, m: t.match(h.re) })).filter(h => h.m).sort((a, b) => a.m.index - b.m.index || b.m[0].length - a.m[0].length)[0];
  const make = (type, params, inputs = [], name = null) => {
    const id = "+" + (made.length + 1);
    if (inputs.length > blocks[type].inputs.length && !blocks[type].variadic) fail(`« ${blocks[type].label} » prend ${blocks[type].inputs.length} entrée${blocks[type].inputs.length > 1 ? "s" : ""}, pas ${inputs.length}.`);
    actions.push({ do: "add", id, type, params, name, inputs: inputs.map((from, i) => [from, blocks[type].variadic ? 0 : i]) });
    made.push({ id, name: name ?? blocks[type].label });
    return id;
  };

  const source = (t, h, name) => {
    let params, rest;
    if (h.type === "normal" && /centree? reduite?/.test(t)) t = t.replace(/centree? reduite?/, "");
    [rest, params] = readAll(h.type === "modulus" || h.type === "constant" ? t : t.replace(h.re, h.type === "die" ? "" : " "), h.type);
    if (h.type === "die" && params.sides === undefined) { const m = rest.match(/^(?:un )?@? ?(\d+)$/); if (m) { params.sides = +m[1]; rest = ""; } }
    if (h.type === "vector") params.kind = /reels?/.test(h.m[0]) ? "real" : "complex";
    if (h.type === "modulus" && params.m !== undefined) params.phase = "psk";
    nothingLeft(rest);
    return make(h.type, { ...h.preset, ...params }, [], name);
  };
  // Une expression : bloc existant, source à créer, ou opération sur d'autres expressions. Rend l'identifiant.
  function expression(t, name = null) {
    t = t.trim();
    const fresh = /^(?:de )?une? /.test(t), old = !fresh && !name && find(label(t)[0]);
    if (old) return old.id;
    let own;
    const cond = t.match(/^(?:de )?si (.+?) (?:, )?alors (.+?)(?: (?:, )?sinon (.+))?$/);
    if (cond) return make("where", {}, cond.slice(1).filter(Boolean).map(x => operand(x)), name);
    const keep = t.match(new RegExp(`^(.*?) ?(?:et |en |, )*(?:garde|garder|gardant|garde moi)(?: que)? (?:les |la |le )?(\\d+ )?(?:meilleure?s?|plus (grande?s?|petite?s?))(.*)$`));
    if (keep) {
      const n = strip(keep[1]).match(/^(\d+) (.+)$/) ?? fail("Dis combien de tirages, par exemple « 4 dés, garde les 3 meilleurs ».");
      [, own] = label(keep[4]);
      const low = /petit/.test(keep[3] ?? ""), k = keep[2] ? +keep[2] : 1;
      return make("repeat", { n: +n[1], agg: k === 1 ? (low ? "min" : "max") : low ? "sum_bottom" : "sum_top", k }, [expression("un " + n[2])], name ?? own);
    }
    for (const [op, words] of COMPARE) {
      const m = t.match(word(words));
      if (!m) continue;
      let right = t.slice(m.index + m[0].length).trim();
      [right, own] = label(right);
      const left = operand(t.slice(0, m.index)), number = strip(right).match(new RegExp(`^${VALUE}$`, "u")) ?? right.match(new RegExp(`^${VALUE}$`, "u"));
      return number && !find(right) ? make("compare", { op, value: value(number[1]) }, [left], name ?? own) : make("compare", { op }, [left, operand(right)], name ?? own);
    }
    const given = t.match(/^(.+?) sachant (?:que )?(.+)$/);
    if (given) { [given[2], own] = label(given[2]); return make("given", {}, [operand(given[1]), expression(given[2])], name ?? own); }

    const h = head(t), type = h?.type, first = h && strip(t.slice(0, h.m.index));
    if (h && (!first || /^\d+$/.test(first) || /^\d+(?:eme|e|er)?$/.test(first) || !find(first, false))) {
      const after = t.slice(h.m.index + h.m[0].length).trim();
      if (type === "exponential" && /^(?:de|le|la)/.test(after) && !readAll(after, type)[1].mean && (find(after) || head(after)))
        return make("apply", { f: "exp" }, [operand(after)], name);
      if (blocks[type].law) {
        [t, own] = label(t);
        if (/^[2-9]\d*$|^1\d+$/.test(first)) fail(`Dis quoi faire des ${first} tirages, par exemple « la somme de ${first}… » ou « le maximum de ${first}… ».`);
        return source(t, h, name ?? own);
      }
      return operation(h, after, t, name);
    }
    // Sans nom de bloc : « A plus B », « A moins B », « A fois B ».
    for (const [sign, op] of [["plus", "add"], ["moins", "sub"], ["fois|multiplie par", "mul"], ["divise par|sur", "div"]]) {
      const parts = t.split(new RegExp(` (?:${sign}) `));
      if (parts.length > 1) { [parts[parts.length - 1], own] = label(parts.at(-1)); return make(op, {}, parts.map(p => operand(p)), name ?? own); }
    }
    const loose = find(t, false);
    if (loose && !name) return loose.id;
    return fail(strip(t) ? `Je ne trouve pas de bloc « ${said(strip(t))} ».` : "Dis quel bloc ajouter, par exemple « une normale de moyenne 2 ».");
  }
  const operand = t => strip(t) ? expression(t) : fail("Il manque un bloc dans la phrase.");
  const said = t => t.replace(/§\d+/g, "").replace(/ @ le /g, " au ").replace(/@/g, "à").replace(/dice/g, "dé").replace(/ de le /g, " du ").trim();

  function operation(h, after, t, name) {
    const { type } = h, b = blocks[type];
    let params = {}, own;
    if (type === "component") [t, params] = readAll(t, type), after = t.replace(/^(?:le |un )?/, "");
    // « La somme de 4 dés » : une source tirée plusieurs fois.
    const many = MANY[type] && after.match(/^(?:de |entre )?(\d+) (.+)$/), inside = many && head(many[2]);
    if (many && inside && blocks[inside.type].law && inside.m.index === 0 && !/ et (?:de )?une? /.test(many[2])) {
      [many[2], own] = label(many[2]);
      return make("repeat", { n: +many[1], agg: MANY[type] }, [expression("un " + many[2])], name ?? own);
    }
    if (type !== "component" && SETTINGS[type]) [after, params] = readAll(after, type);
    if (type === "apply" && h.preset.f === "log" && /^10(?= |$)/.test(after)) fail("Pour un logarithme en base 10, demande des décibels.");
    if (!strip(label(after)[0])) { [after, own] = label(after); return make(type, { ...h.preset, ...params }, [], name ?? own); }
    if (b.inputs.length === 1 && !b.variadic) {
      let input;
      [after, own] = ownLabel(after);
      input = operand(after);
      return make(type, { ...h.preset, ...params }, [input], name ?? own);
    }
    [after, own] = ownLabel(after);
    return make(type, { ...h.preset, ...params }, operands(after), name ?? own);
  }
  // Un nom dit après un bloc existant est celui de l'opération : « la somme de A et B appelée Total ».
  function ownLabel(t) {
    const [bare, own] = label(t);
    if (!own) return [t, null];
    const before = t.slice(0, t.indexOf("§")).split(/ (?:et|avec|plus|,) /).at(-1), tail = t.slice(t.indexOf("§")).replace(/^§\d+/, "").trim();
    return tail || find(before) || !/(?:^| )une? /.test(before + " ") ? [bare, own] : [t, null];
  }
  function operands(t) {
    const parts = t.split(/ (?:et|avec|plus|contre|,) (?:et )?/), out = [];
    for (let i = 0; i < parts.length; i++) {
      let p = parts[i];
      if (!strip(p)) continue;
      const h = !find(p) && head(p), nested = h && !blocks[h.type].law;
      if (nested) p = parts.slice(i).join(" et "), i = parts.length;
      // « de moyenne 2 et d'écart-type 3 » : la suite appartient au même bloc.
      else while (i + 1 < parts.length && !find(parts[i + 1]) && !startsBlock(parts[i + 1])) p += " " + parts[++i];
      out.push(operand(p));
    }
    return out;
  }
  const startsBlock = t => { const h = head(t); return h && !strip(t.slice(0, h.m.index)) && !(readAll("x " + strip(t), "normal")[0] !== "x " + strip(t) && !/(?:^| )une? /.test(t)); };

  function command(t) {
    let m;
    if (/^(?:annule|annuler|retour)(?: |$)/.test(t)) return actions.push({ do: "undo" });
    if (/^(?:retablis|retablir)(?: |$)/.test(t)) return actions.push({ do: "redo" });
    if (m = t.match(/^(?:supprime|supprimer|efface|effacer|enleve|retire) (.+)$/)) {
      const n = find(m[1]) ?? fail(`Je ne trouve pas de bloc « ${said(strip(m[1]))} ».`);
      return actions.push({ do: "remove", id: n.id });
    }
    if (m = t.match(/^(?:renomme|renommer|appelle)(?: (.+?))? §(\d+)$/)) {
      const n = find(/^(?:le|la)?$/.test(m[1] ?? "") ? "ca" : m[1]) ?? fail(`Je ne trouve pas de bloc « ${said(strip(m[1]))} ».`);
      return actions.push({ do: "rename", id: n.id, name: labels[+m[2]] });
    }
    if (m = t.match(/^(?:relie|relier|connecte|connecter|branche|brancher|lie) (.+)$/)) {
      let port = null, s = m[1];
      const p = s.match(/ (?:sur|@|dans|comme)(?: le| la)?(?: entree)? (h ?0|h ?1|condition|alors|sinon|si)(?: de| du)?(?= |$)/);
      if (p) { port = p[1].replace(" ", ""); s = (s.slice(0, p.index) + " @ " + s.slice(p.index + p[0].length)).trim(); }
      for (const x of s.matchAll(/ (?:@|sur|avec|vers|dans|et) /g)) {
        const to = find(s.slice(x.index + x[0].length)), from = s.slice(0, x.index).split(/ (?:et|,) /).map(f => find(f));
        if (to && from.every(Boolean)) return from.forEach(f => actions.push({ do: "connect", from: f.id, to: to.id, port }));
      }
      return fail("Dis par exemple « relie Dé à Somme », avec les noms affichés sur les blocs.");
    }
    if (m = t.match(new RegExp(`^${CREATE} (?:une )?(?:nouvelle )?variable (\\S+)${LINK} ${VALUE}$`, "u"))) return actions.push({ do: "variable", name: variableName(m[1]), value: value(m[2]) });
    if (m = t.match(new RegExp(`^(?:regle|mets|met|change|changer|modifie|modifier|passe) (.+?) (?:@|en|egale? @|par) ${VALUE}$`, "u"))) {
      const what = strip(m[1]), v = value(m[2]);
      if (vars.has(what.replace(/^variable /, ""))) return actions.push({ do: "variable", name: vars.get(what.replace(/^variable /, "")), value: v });
      const at = what.indexOf(" de "), n = at < 0 ? find("ca") : find(what.slice(at + 4)) ?? fail(`Je ne trouve pas de bloc « ${said(what.slice(at + 4))} ».`);
      const type = nodes.find(x => x.id === n.id)?.type ?? actions.find(a => a.id === n.id).type;
      const [, params] = readAll(`${at < 0 ? what : what.slice(0, at)} ${m[2]}`, type), before = Object.keys(params).length ? params : readAll(`${m[2]} ${at < 0 ? what : what.slice(0, at)}`, type)[1];
      if (!Object.keys(before).length) fail(`« ${blocks[type].label} » n'a pas de réglage « ${said(at < 0 ? what : what.slice(0, at))} ».`);
      return actions.push({ do: "set", id: n.id, params: before });
    }
    const [bare, name] = label(t);
    if (m = bare.match(new RegExp(`^multiplie (.+?) par ${VALUE}(?: (?:et|puis) ajoute ${VALUE})?$`, "u"))) return make("affine", { a: value(m[2]), b: m[3] ? value(m[3]) : 0 }, [operand(m[1])], name);
    if ((m = bare.match(new RegExp(`^ajoute ${VALUE} @ (.+)$`, "u"))) && find(m[2])) return make("affine", { a: 1, b: value(m[1]) }, [operand(m[2])], name);
    if (m = bare.match(/^repete (.+?) (\d+) fois(.*)$/)) {
      const agg = /moyenne/.test(m[3]) ? "mean" : /max/.test(m[3]) ? "max" : /min/.test(m[3]) ? "min" : "sum";
      return make("repeat", { n: +m[2], agg }, [operand(m[1])], name);
    }
    if (m = t.match(/^compare (.+)$/)) {
      if (COMPARE.some(([, w]) => word(w).test(m[1]))) return expression(m[1]);
      const [s, own] = label(m[1]), at = s.match(/ (?:@|et|avec) /) ?? fail("Dis par exemple « compare Total à 11 ».");
      const right = s.slice(at.index + at[0].length), number = right.match(new RegExp(`^${VALUE}$`, "u"));
      return number ? make("compare", { value: value(number[1]) }, [operand(s.slice(0, at.index))], own) : make("compare", {}, [operand(s.slice(0, at.index)), operand(right)], own);
    }
    expression(t.replace(new RegExp(`^(?:est ce que |alors |euh |ensuite |maintenant |s il te plait )*(?:${CREATE} )?`), ""));
  }
  const variableName = s => text.match(new RegExp(`(?<=variable\\s+)\\S+`, "i"))?.[0].replace(/[^\p{L}\d_]/gu, "") ?? s;

  // Les noms donnés gardent l'écriture d'origine : on les met de côté avant de découper la phrase.
  let t = clean(text);
  const raw = text.replace(/[’']/g, "' ").split(/\s+/).filter(Boolean);
  const keepName = key => {
    const n = key.split(" ").length;
    for (let size = 1; size <= n + 1; size++) for (let i = 0; i + size <= raw.length; i++) {
      const piece = raw.slice(i, i + size).join(" ").replace(/[.,;!?]+$/, "");
      if (clean(piece) === key) return capital(piece.replace(/' /g, "'"));
    }
    return capital(said(key));
  };
  const others = nodes.map(n => clean(n.name).replace(/ ?, ?/g, " ").replace(/[^\w @]/g, "\\$&")).filter(Boolean);
  const stop = STOP + (others.length ? `|de (?:le |la |les )?(?:${others.join("|")})(?= |$)` : "");
  t = t.replace(new RegExp(`(?<=^| )${CALLED} (.+?)(?= (?:${stop})(?: |$)|$)`, "g"), (_, name) => `§${labels.push(keepName(name)) - 1}`);
  t = t.replace(/(?<=^|, |puis |et )(renomme|renommer) (.+?) en (.+?)(?= puis |$| ,)/g, (_, v, a, name) => `${v} ${a} §${labels.push(keepName(name)) - 1}`);
  t = t.replace(/(?<=^|, |puis |et )appelle (le |la |ca )?(.+?)(?= puis |$| ,)/g, (_, a, name) => /§/.test(name) ? _ : `appelle ca §${labels.push(keepName(name)) - 1}`);
  t = t.replace(new RegExp(`(?<=^| )(?:entre|de) ${VALUE} (?:et|@) ${VALUE}(?= |$)(?! faces)`, "gu"), "minimum $1 maximum $2");
  // « … puis … », « … et relie … » : plusieurs ordres dans la même phrase.
  const orders = t.split(new RegExp(`(?: ,)?(?: et)? (?:puis|ensuite|apres)(?: et)? | (?:et|,)(?: ,)? (?=(?:${VERBS}) )(?!ajoute ${VALUE}(?: |$))`, "u"));
  for (const o of orders) {
    const s = o.replace(/^(?:[ ,]|et )+|[ ,]+$/g, "").replace(/ , (?=garde)/g, " ").trim();
    if (s) command(s);
  }
  if (!actions.length) fail("Je n'ai rien entendu.");
  return actions;
}

// Une seule lettre d'écart : la dictée déforme parfois les noms.
function near(a, b) {
  if (Math.abs(a.length - b.length) > 1) return false;
  let i = 0;
  while (i < a.length && a[i] === b[i]) i++;
  const [x, y] = [a.slice(i), b.slice(i)];
  return x.slice(1) === y.slice(1) || x === y.slice(1) || x.slice(1) === y;
}
