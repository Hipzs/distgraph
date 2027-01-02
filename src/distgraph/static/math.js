// Convertit en MathML le sous-ensemble de LaTeX produit par formulas.py.
const NS = "http://www.w3.org/1998/Math/MathML";
const m = (tag, kids = [], attrs = {}) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids);
  return e;
};
const SYM = { min: "min", iff: "⟺", varphi: "φ", propto: "∝", lfloor: "⌊", rfloor: "⌋", ln: "ln", cos: "cos", det: "det", log: "log", alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", zeta: "ζ", eta: "η", theta: "θ", kappa: "κ", lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", rho: "ρ", sigma: "σ", tau: "τ", phi: "φ", chi: "χ", psi: "ψ", omega: "ω", Gamma: "Γ", Delta: "Δ", Lambda: "Λ", Sigma: "Σ", Phi: "Φ", Psi: "Ψ", Omega: "Ω" };
const OPS = { sim: "∼", le: "≤", approx: "≈", infty: "∞", ge: "≥", ne: "≠", cdot: "⋅", in: "∈", notin: "∉", mid: "∣", ldots: "…", times: "×", "{": "{", "}": "}" };
const CAL = { N: "𝒩", C: "𝒞", U: "𝒰", B: "ℬ", P: "𝒫" };

export function math(tex, display = true) {
  const toks = tex.match(/\\[A-Za-z]+|\\.|\d+(?:\{,\}\d+)?|[^\s]|\s+/g) ?? [];
  let i = 0;
  const skip = () => { while (/^\s+$/.test(toks[i] ?? "")) i++; };
  const raw = () => { let s = "", d = 0; skip(); i++; for (; i < toks.length; i++) { if (toks[i] === "{") d++; if (toks[i] === "}" && !d--) break; s += toks[i]; } i++; return s; };
  const row = end => { const out = []; for (skip(); i < toks.length && !end(toks[i]); skip()) out.push(item()); return out; };
  const group = () => { skip(); if (toks[i] !== "{") return atom(); i++; const r = m("mrow", row(t => t === "}")); i++; return r; };
  function item() {
    const big = toks[i] === "\\sum" || toks[i] === "\\prod", base = atom();
    let sub, sup;
    for (skip(); toks[i] === "_" || toks[i] === "^" || toks[i] === "'"; skip()) {
      const t = toks[i++];
      if (t === "_") sub = group(); else if (t === "'") sup = m("mrow", [m("mo", ["′"])]); else { const g = group(); sup = sup ? m("mrow", [sup, g]) : g; }
    }
    const kind = big && display ? ["munder", "mover", "munderover"] : ["msub", "msup", "msubsup"];
    return sub && sup ? m(kind[2], [base, sub, sup]) : sub ? m(kind[0], [base, sub]) : sup ? m(kind[1], [base, sup]) : base;
  }
  function atom() {
    skip();
    const t = toks[i++] ?? "";
    if (t === "{") { i--; return group(); }
    if (/^\d/.test(t)) return m("mn", [t.replace("{,}", ",")]);
    if (t === "E" && toks[i] === "[") return m("mi", ["𝔼"]);        // espérance, à ne pas confondre avec une énergie E
    if (/^[A-Za-zχ]$/.test(t)) return m("mi", [t]);
    if (t[0] !== "\\") return m("mo", [t === "-" ? "−" : t], "()|".includes(t) ? { stretchy: "false" } : {});
    const c = t.slice(1);
    if (c === "frac") return m("mfrac", [group(), group()]);
    if (c === "binom") return m("mrow", [m("mo", ["("]), m("mfrac", [group(), group()], { linethickness: "0" }), m("mo", [")"])]);
    if (c === "sqrt") {
      if (toks[i] !== "[") return m("msqrt", [group()]);
      i++; const n = row(t => t === "]"); i++; return m("mroot", [group(), m("mrow", n)]);
    }
    if (c === "sum" || c === "prod") return m("mo", [c === "sum" ? "∑" : "∏"], { largeop: "true" });
    if (c === "int") return m("mo", ["∫"], { largeop: "true" });
    if (c === "left") { const open = toks[i++], r = row(x => x === "\\right"); i++; return m("mrow", [m("mo", [open]), ...r, m("mo", [toks[i++]])]); }
    if (c === "text") return m("mtext", [raw().replace(/^\s|\s$/g, "\u00a0")]);
    if (c === "mathbb") return m("mi", [raw() === "E" ? "𝔼" : "?"]);
    if (c === "mathcal") return m("mi", [[...raw()].map(x => CAL[x] ?? x).join("")]);
    if (c === "mathbf") { const s = raw(); return m("mi", [SYM[s.slice(1)] ?? s], { style: "font-weight:bold" }); }
    if (c === "," || c === ";") return m("mspace", [], { width: c === "," ? "0.17em" : "0.6em" });
    if (SYM[c]) return m("mi", [SYM[c]]);
    return m("mo", [OPS[c] ?? c]);
  }
  return m("math", [m("mrow", row(() => false))], display ? { display: "block" } : {});
}
