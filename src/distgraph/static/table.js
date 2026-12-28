// Le tableau de données dans l'interface : lire ses colonnes (comme fit.py et learning.py), et les proposer aux blocs qui apprennent.

const number = (cell, comma) => { const t = cell.trim().replace(/[\s\u00a0\u202f]/g, ""), v = comma ? t.replace(",", ".") : t; return /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(v) ? +v : null; };
const YES = ["1", "oui", "vrai", "yes", "true", "positif"];
/** Une ligne de CSV, guillemets compris. */
function cells(line, sep) {
  if (!sep) return [line];
  const out = [""]; let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (c === '"') { if (quoted && line[i + 1] === '"') { out[out.length - 1] += c; i++; } else quoted = !quoted; }
    else if (c === sep && !quoted) out.push("");
    else out[out.length - 1] += c;
  }
  return out;
}
const known = new Map();
/** [{ name, words (null pour des nombres), kinds, many (plus de deux nombres), usual (valeur ordinaire) }] */
export function columnsOf(text) {
  text = String(text ?? "");
  if (known.has(text)) return known.get(text);
  const lines = text.replace(/^\ufeff/, "").split(/\r?\n/).filter(l => l.trim()), head = lines.slice(0, 50), often = s => head.filter(l => l.includes(s)).length > head.length / 2;
  const body = head.length > 1 ? head.slice(1) : head, one = body.every(l => l.split(",").length <= 2 && number(l, true) !== null) && body.some(l => l.includes(",")) && (!(head[0] ?? "").includes(",") || number(head[0], true) !== null);
  const sep = [";", "\t"].find(often) ?? (!one && often(",") ? "," : null), comma = sep !== ",";
  const rows = lines.map(l => cells(l, sep)), titled = rows.length && !rows[0].some(c => number(c, comma) !== null), data = rows.slice(titled ? 1 : 0), names = [];
  for (let j = 0; j < Math.max(0, ...rows.map(r => r.length)); j++) { let n = titled && rows[0][j]?.trim() || `Colonne ${j + 1}`; while (names.includes(n)) n += " (bis)"; names.push(n); }
  const out = names.map((name, j) => {
    const all = data.map(r => (r[j] ?? "").trim()).filter(Boolean), nums = all.map(c => number(c, comma)).filter(v => v !== null);
    if (nums.length && nums.length >= .8 * all.length) {
      const v = [...new Set(nums)].sort((a, b) => a - b), order = [...nums].sort((a, b) => a - b), m = order.length;
      return { name, words: null, many: v.length > 2, kinds: v.length <= 2 ? v.map(String) : null, usual: (order[m - 1 >> 1] + order[m >> 1]) / 2 };
    }
    const count = {}; for (const w of all) count[w] = (count[w] ?? 0) + 1;
    const words = Object.keys(count).sort();
    return { name, words, many: false, kinds: words, usual: words.reduce((a, b) => count[b] > count[a] ? b : a, words[0]) };
  });
  if (known.size > 20) known.clear();
  known.set(text, out);
  return out;
}

const FITS = { regression: c => c.many, logistic: c => c.kinds?.length === 2, naive_bayes: c => c.kinds?.length > 1 && c.kinds.length <= 12, groups: c => c.many, bootstrap: c => !c.words || c.words.length === 2, linear: c => c.many, bayes: c => c.kinds?.length > 1 && c.kinds.length <= 12, auto: c => c.many || c.kinds?.length > 1 && c.kinds.length <= 12 };
const same = (a, b) => a.trim().toLowerCase() === b.trim().toLowerCase();

/** Les réglages d'un bloc qui apprend, une fois un tableau branché. Rend null pour garder le champ ordinaire. */
export default function fields({ el, n, p, cols, fmt, set }) {
  if (!cols?.length) return null;
  const find = name => cols.find(c => same(c.name, name ?? "")), kind = n.type === "quality" ? n.params.model ?? "auto" : n.type, fits = FITS[kind];
  const auto = n.type === "groups" ? cols.find(fits) : kind === "auto" ? cols.at(-1) : [...cols].reverse().find(fits);
  const target = String(n.params.target ?? "").trim() ? find(n.params.target) : auto;
  const row = (input, wide = true) => { const r = el(input.tagName === "SELECT" ? "label" : "div", { className: "param" + (wide ? " wide" : "") }, el("span", {}, p.label), input); return r; };
  const pick = (options, value, first) => {
    const s = el("select", {}, el("option", { value: "" }, first), ...options.map(o => el("option", { value: o }, o)));
    if (value && !options.some(o => same(o, value))) s.append(el("option", { value }, `${value} (absente)`));
    s.value = options.find(o => same(o, value)) ?? value; s.onchange = () => set({ [p.name]: s.value }); s.dataset.key = n.id + ":" + p.name;
    return s;
  };
  const value = String(n.params[p.name] ?? "").trim();
  if (p.name === "target" || p.name === "column") {
    const s = pick(cols.filter(fits).map(c => c.name), value, auto ? `${auto.name} (choix automatique)` : "aucune ne convient");
    if (p.name === "target") s.onchange = () => set({ target: s.value, using: "", at: "", ...("wanted" in n.params ? { wanted: "" } : {}) });      // les autres choix dépendaient de cette colonne
    return row(s);
  }
  if (p.name === "other") { const c = String(n.params.column ?? "").trim() ? find(n.params.column) : auto; return row(pick(cols.filter(d => d !== c && FITS.bootstrap(d)).map(d => d.name), value, "la première possible")); }
  if (p.name === "wanted") {
    if (!target?.kinds) return n.type === "quality" ? "" : null;
    const usual = target.kinds.find(k => YES.includes(k.toLowerCase())) ?? target.kinds.at(-1);
    return row(pick(target.kinds, value, usual + " (choix automatique)"));
  }
  const free = cols.filter(c => c !== target), named = String(n.params.using ?? "").split(/[;\n]/).map(t => t.trim()).filter(Boolean), used = named.length ? named.map(find).filter(Boolean) : free;
  if (p.name === "using") {
    const chips = free.map(c => {
      const b = el("button", { type: "button", className: "chip", "aria-pressed": used.includes(c) }, c.name);
      b.onclick = () => { const next = free.filter(d => d === c ? !used.includes(c) : used.includes(d)); if (next.length) set({ using: next.length === free.length ? "" : next.map(d => d.name).join(" ; "), at: "" }); };
      return b;
    });
    return row(el("div", { className: "chips" }, ...chips));
  }
  if (p.name === "at") {
    const parts = value ? value.split(/[;\n]/).map(t => t.trim()) : [], show = v => typeof v === "number" ? String(+v.toPrecision(6)).replace(".", ",") : v;
    const now = used.map((c, k) => parts.length === used.length ? parts[k] : show(c.usual));
    const inputs = used.map((c, k) => {
      const i = c.words ? el("select", {}, ...c.words.map(w => el("option", { value: w }, w))) : el("input", { inputMode: "decimal", title: "Un nombre, ou une de tes variables" });
      i.value = now[k]; i.dataset.key = `${n.id}:at:${c.name}`;
      i[c.words ? "onchange" : "oninput"] = () => { now[k] = i.value.trim(); if (now[k]) set({ at: now.join(" ; ") }, false); };
      return el("label", { className: "param" }, el("span", {}, c.name), i);
    });
    return el("div", { className: "case" }, el("span", {}, p.label), ...inputs);
  }
  return null;
}
