// Nombres avec unité : « 5 mV » se lit 0,005. La table vient d'units.py ; ici, seulement la lecture et l'écriture.
let table = { units: {}, prefix: {} };
export const setTable = t => { if (t) table = t; };

const symbol = s => Object.hasOwn(table.units, s) ? table.units[s] : (u => u?.[2] ? [u[0] * table.prefix[s[0]], u[1]] : null)(Object.hasOwn(table.prefix, s[0] ?? "") && Object.hasOwn(table.units, s.slice(1)) ? table.units[s.slice(1)] : null);
/** « km/h » -> son échelle en unités de base, ou null. */
export function scaleOf(text) {
  const t = String(text).replaceAll("μ", "µ").replaceAll("²", "^2").replaceAll("³", "^3").replaceAll("**", "^").replace(/\s/g, "");
  if (!/^[A-Za-zµΩ°%€$]+(\^?[+-]?\d+)?([·*./][A-Za-zµΩ°%€$]+(\^?[+-]?\d+)?)*$/.test(t)) return null;
  let scale = 1, sign = 1;
  for (const m of t.matchAll(/([·*./]?)([A-Za-zµΩ°%€$]+)(?:\^?([+-]?\d+))?/g)) {
    const u = symbol(m[2]);
    if (!u) return null;
    if (m[1] === "/") sign = -1;
    scale *= u[0] ** (sign * +(m[3] ?? 1));
  }
  return scale;
}
/** « 0,5 mV » -> { value: 0.0005, unit: "mV" }, ou null. */
export function read(text) {
  const m = /^\s*([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zµμΩ°%€$].*?)\s*$/.exec(text), scale = m && scaleOf(m[2]);
  return scale ? { value: +(+m[1].replace(",", ".") * scale).toPrecision(15), unit: m[2] } : null;
}
/** La valeur d'une variable, écrite dans son unité. */
export const write = (value, unit) => { const k = unit && scaleOf(unit); return k ? `${String(+(value / k).toPrecision(12)).replace(".", ",")} ${unit}` : value; };
const SMALL = { "-5": "f", "-4": "p", "-3": "n", "-2": "µ", "-1": "m", 1: "k", 2: "M", 3: "G" };
/** 5e-7, « W » -> [500, "nW"] : le préfixe qui rend le nombre lisible, quand l'unité est un simple symbole. */
export function nice(x, unit) {
  if (typeof x !== "number" || !x || unit === "€" || !table.units[unit]?.[2] || Math.abs(x) >= .1 && Math.abs(x) < 1e4) return [x, unit];
  const k = Math.min(3, Math.max(-5, Math.floor(Math.log10(Math.abs(x)) / 3 + 1e-12)));
  return !k || k > 0 && ["s", "K"].includes(unit) ? [x, unit] : [x / 1000 ** k, SMALL[k] + unit];
}
