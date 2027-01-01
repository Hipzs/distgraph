"""Formule générale d'un bloc (« f_Z(z) = ∫ f_X(x) f_Y(z − x) dx », « F = ∏ F_i »…), ses entrées écrites avec les variables.

Sert quand le résultat n'a pas de nom : la formule est celle de `formulas`, qui demande ici l'écriture de chaque loi d'entrée.
"""
from __future__ import annotations

import re

import sympy as sp

from . import formulas, rules
from .counts import AT, Counted, law_of
from .engine import NotExact
from .laws import Continuous, Discrete
from .literal import _density, _symbols, cdf, tex, terms, values_of
from .uniforms import _gap as at_most
from .variables import to_sympy

FAILS = NotExact, ValueError
POSITIVE = ("gamma", "rayleigh", "rice", "ncx2", "weibull", "nakagami", "k", "lognormal")
OWN = ("source", "threshold", "detect", "given", "component", "made")          # écrits ailleurs


class Ink:
    """Écrit une loi d'entrée avec les variables ; `used` dit si au moins une l'a été."""

    def __init__(self, node, solver):
        self.solver, self.used, self.nodes = solver, False, {}
        todo, known = list(node.inputs), {id(i) for i in node.inputs}
        for n in todo:          # les entrées, puis ce qu'il y a derrière : une condition parle souvent du bloc d'avant
            if n.dim or len(todo) > 60:
                continue
            try:
                self.nodes.setdefault(id(solver.solver.law(n)), n)
            except FAILS:
                pass
            for i in n.inputs:
                if id(i) not in known:
                    known.add(id(i))
                    todo.append(i)

    def written(self, value):
        """Un paramètre tapé avec des variables."""
        self.used = True
        return _hide(tex(to_sympy(value)))

    def _law(self, law):
        n = self.nodes.get(id(law))
        found = None if n is None else self.solver.base(n)
        return found if found and _symbols(found) else None

    def spread(self, law, name):
        """« F_X(x) = … » ou « P(X=x) = … »."""
        n = self.nodes.get(id(law))
        if n is None:
            return None
        try:
            l = self._law(law)
            if text := l and cdf(l):
                self.used = True
                return [rf"F_{{{name}}}(x) = {_hide(text)}"]
            letter = f"X_{{{name}}}" if name.isdigit() else name
            count = law_of(n, self.solver)
            if count and values_of(n):
                text = Counted(count, None, None, False, point=False).chance_of(AT)
            elif p := self.chance(law):
                self.used = True
                return [rf"P({letter}=1) = {p[0]}"]
            else:
                return None
        except FAILS:
            return None
        self.used = True
        return [rf"P({letter}=x) = {_hide(text)}"]

    def density(self, law, var):
        """(densité, où elle vaut)."""
        try:
            l = self._law(law)
            text = l and _density(l)
        except FAILS:
            return None
        if not text:
            return None
        self.used = True
        where = r"x \ge 0" if l[0] in POSITIVE else rf"{tex(l[1])} \le x \le {tex(l[2])}" if l[0] == "uniform" else ""
        return tuple(re.sub(r"(?<![A-Za-z\\])x(?![A-Za-z])", var, _hide(t)) for t in (text, where))

    def chance(self, law):
        """(p, 1 − p) d'un oui ou non."""
        return self.chance_of(self.nodes.get(id(law)), law)

    def chance_of(self, n, law):
        expected = getattr(self.solver, "expected", None)
        if n is None or expected is None or not isinstance(law, Discrete) or not set(law.values) <= {0, 1}:
            return None
        from .expected import FAILS as MISSES, _short
        try:
            p = expected.mean(n)
            if not p.free_symbols or abs(float(p.subs(values_of(n))) - float(law.mean)) > 1e-6:
                return None
            self.used = True
            return _hide(_short(p)), _hide(_short(1 - p))
        except MISSES:
            return None


def _leaves(node, solver):
    """({valeurs possibles d'une lettre de la règle}, décalage) : largeurs et échelles d'une somme, bornes d'un produit."""
    if node.op == "mul":
        found, todo = [], [node]
        while todo:
            n = todo.pop()
            l = solver.base(n)
            if l and l[0] == "uniform":
                found += [e for e in l[1:3] if e != 0]
            elif n.op == "mul" and not l:
                todo += n.inputs
            else:
                return None
        return found, sp.Integer(0)
    form = terms(node, solver) if node.op in ("add", "sub") else None
    if not form:
        return None
    env, found, shift = values_of(node), [], form[1]
    for n, k in form[0].items():
        l, up = solver.base(n), float(sp.N(k.subs(env))) > 0
        if l and l[0] == "uniform":
            found.append((l[2] - l[1]) * (k if up else -k))
            shift += k * (l[1] if up else l[2])
        elif l and l[0] == "gamma":
            found.append(l[2] * (k if up else -k))
        else:
            return None
    return found, shift


def ruled(node, solver):
    """La formule toute faite de `rules`, ses lettres a, b, c, d remplacées par celles des blocs. None si c'est ambigu."""
    law = solver.solver.law(node)
    known = _leaves(node, solver) if getattr(law, "rule", None) else None
    if not known:
        return None
    rule, values, _ = law.rule
    found, shift = known
    env, named, defined = values_of(node), {}, []
    for letter, v in zip(rules.LETTERS, values):
        same = {sp.simplify(e) for e in found if abs(float(sp.N(e.subs(env))) - v) <= 1e-9 * v}
        if len(same) != 1:          # deux longueurs égales aujourd'hui, mais pas toujours
            return None
        named[letter] = same.pop()
    shift = sp.simplify(shift)
    if not any(e.free_symbols for e in (*named.values(), shift)):
        return None
    taken = {str(s) for e in (*named.values(), shift) for s in e.free_symbols}
    written = {}
    for letter, e in named.items():
        written[letter] = tex(e) if e.is_Symbol else rf"L_{{{len(defined) + 1}}}"
        if not e.is_Symbol:
            defined.append(f"{written[letter]} = {tex(e)}")
    x = "x" if shift == 0 else next(t for t in "utyzv" if t not in taken)
    put = lambda t: re.sub(r"(?<![A-Za-z\\])[abcd](?![A-Za-z])", lambda m: written[m[0]], t).replace("@x@", x)
    out = [put(p[3]) for p in rule["pieces"]]
    if len(out) > 1:
        out.insert(0, rf"\text{{densité exacte, en {len(out)} intervalles}}")
    if shift != 0:
        defined.append(f"{x} = x - " + (rf"\left({tex(shift)}\right)" if shift.is_Add or shift.could_extract_minus_sign() else tex(shift)))
    order = [sp.sympify(c, locals={k: sp.Symbol(k) for k in rules.LETTERS}).subs({sp.Symbol(k): e for k, e in named.items()}, simultaneous=True) * (s or 1) for c, s in rule["conditions"]]
    order = [sp.expand(sp.Mul(*(f for f in sp.Mul.make_args(sp.factor(e)) if not (f.is_Symbol and f.is_positive)))) for e in order if e.free_symbols]
    positive = lambda e: e != 0 and all(t.as_coeff_Mul()[0] > 0 and t.is_positive for t in sp.Add.make_args(sp.expand(e)))
    order = [e for e in order if not any(positive(e - f) for f in order)]          # a ≤ b + m quand on a déjà a ≤ b
    return out + ([r",\; ".join(defined)] if defined else []) + ([r"\text{valable pour } " + r",\; ".join(at_most(-e) for e in order)] if order else [])


def _ratio(node, solver):
    """Quotient de deux exponentielles."""
    if node.op != "div":
        return None
    a, b = map(solver.base, node.inputs)
    if not (a and b and a[0] == b[0] == "gamma" and a[1] == b[1] == 1 and node.inputs[0] is not node.inputs[1]):
        return None
    k = sp.simplify(a[2] / b[2])
    return [rf"F(x) = \frac{{x}}{{x+{tex(k)}}},\; x \ge 0"] if k.free_symbols else None


HIDDEN = {"A": "\ue000", "B": "\ue001"}


def _hide(text):
    """Les variables A et B de l'utilisateur ne sont pas les entrées A et B d'une comparaison."""
    return re.sub("(?<![A-Za-z])[AB](?![A-Za-z0-9_])", lambda m: HIDDEN[m[0]], text)


def _compared(node, solver):
    """P(A > k) quand A est une somme ou une différence dont la loi n'a pas de nom."""
    expected = getattr(solver, "expected", None)
    if node.op not in ("gt", "ge") or expected is None:
        return None
    from . import others
    from .expected import FAILS as MISSES
    laws = [solver.law(i) for i in node.inputs]
    sides = [_hide(tex(l[1])) if l and l[0] == "const" else name for l, name in zip(laws, "AB")]
    ask, real = rf"P({sides[0]} {'>' if node.op == 'gt' else chr(92) + 'ge'} {sides[1]})", float(solver.solver.law(node).mean)
    try:
        p, text, notes = others.chance(expected, node)
        if p.free_symbols and abs(float(sp.N(p.subs(values_of(node)))) - real) <= 1e-6:
            short = "" if p.has(sp.exp) else tex(p)
            return [f"{ask} = {_hide(short if short and len(short) < len(text) else text)}", *(_hide(t) for t in notes if "W(" in text or "W(" not in t)]
    except MISSES:
        pass
    for k, (l, other) in enumerate(zip(laws, reversed(node.inputs))):          # un seuil avec des lettres, une loi sans formule
        if l and l[0] == "const" and l[1].free_symbols and isinstance(solver.solver.law(other), Continuous):
            return [f"{ask} = {'1-' if k else ''}F_{'AB'[1 - k]}({sides[k]}) = {formulas.num(real)}"]
    return None


def general(node, solver, flipped=False):
    """Lignes LaTeX, ou None si aucune variable n'y apparaîtrait. `flipped` : A < B, calculé comme B > A."""
    out = _general(node, solver)
    if not out:
        return None
    if flipped:
        out = formulas.named(node, out, True)
    return [t.replace("\ue000", "A").replace("\ue001", "B") for t in out]


def _general(node, solver):
    if node.op in OWN or node.dim:
        return None
    try:
        if found := ruled(node, solver) or _ratio(node, solver) or _compared(node, solver):
            return found
    except FAILS:
        pass
    ink = Ink(node, solver)
    mark = formulas.INK.set(ink)
    try:
        out = formulas.describe(node, solver.solver)
    except FAILS:
        return None
    finally:
        formulas.INK.reset(mark)
    try:          # un oui ou non : sa probabilité dit tout
        if out[0].startswith(("F(x) =", "Y =")) and (p := ink.chance_of(node, solver.solver.law(node))):
            out = [f"P(Y=1) = {p[0]}", *(t for t in out if not t.startswith("P(Y="))]
    except FAILS:
        pass
    return out if ink.used else None


separated = r",\, ".join


def _group(e, front=""):
    """Un facteur, entre parenthèses si c'est une somme ; un nombre se multiplie tout de suite."""
    if e.is_number:
        return tex(e * (int(front) if front else 1))
    return f"{front} " * bool(front) + (rf"\left({tex(e)}\right)" if e.is_Add else tex(e))


def source(node, solver):
    """Lois simples qui n'ont pas d'autre écriture avec des lettres : Bernoulli, hypergéométrique, avis, valeurs extrêmes…"""
    if node.op != "source" or not node.symbols:
        return None
    kind, args = node.symbols
    p = [sp.nsimplify(to_sympy(a), rational=True) for a in args]
    if not any(a.free_symbols for a in p):
        return None
    t = list(map(tex, p))
    if kind == "discrete":
        half = len(p) // 2
        total = sp.simplify(sp.Add(*p[half:]))
        pairs = [(v, sp.simplify(q / total)) for v, q in zip(p[:half], p[half:])]
        if pairs and {v for v, _ in pairs} == {sp.Integer(0), sp.Integer(1)}:
            pairs.sort(key=lambda a: -a[0])
        return [rf"P(X={tex(v)}) = {tex(q)}" for v, q in pairs]
    if kind == "hypergeom":
        size, good, n = p
        return [rf"X \sim \mathcal{{H}}\left({separated(t)}\right)",
                rf"P(X=x) = \frac{{\binom{{{t[1]}}}{{x}} \binom{{{tex(size - good)}}}{{{t[2]}-x}}}}{{\binom{{{t[0]}}}{{{t[2]}}}}}"]
    if kind == "cn":
        re_, im, var = p
        mean = (tex(re_) + " + " if re_ != 0 else "") + ("" if im == 1 else (rf"\left({t[1]}\right)" if im.is_Add else t[1]) + r" \, ") + "i"
        return [rf"Z \sim \mathcal{{CN}}\left({mean},\, {t[2]}\right)", rf"f(z) = \frac{{1}}{{{tex(sp.pi * var)}}} e^{{-\frac{{\left|z-\left({mean}\right)\right|^{{2}}}}{{{t[2]}}}}}" if var != 1 else rf"f(z) = \frac{{1}}{{\pi}} e^{{-\left|z-\left({mean}\right)\right|^{{2}}}}"]
    x = sp.Symbol("x", real=True)
    if kind in ("gev", "gumbel"):
        m, s, k = p
        if kind == "gumbel":
            return [rf"X \sim \text{{Gumbel}}\left({t[0]},\, {t[1]}\right)", rf"F(x) = e^{{-e^{{-\frac{{{tex(x - m)}}}{{{t[1]}}}}}}}"]
        return [rf"X \sim \text{{GEV}}\left({separated(t)}\right)", rf"F(x) = e^{{-\left({tex(1 + k * (x - m) / s)}\right)^{{{tex(-1 / k)}}}}}"]
    if kind in ("pert", "triangle", "quantiles"):
        a, m, b = p
        if kind == "quantiles":
            return [",\\; ".join(rf"P(X \le {v}) = {q}" for v, q in zip(t, ("0{,}1", "0{,}5", "0{,}9")))]
        area = lambda e: tex(e * (b - a)) if (e * (b - a)).is_number else f"{_group(b - a)} \\, {_group(e)}"
        if kind == "triangle":
            return [rf"X \sim \text{{Triangle}}\left({t[0]},\, {t[1]},\, {t[2]}\right)",
                    rf"f(x) = \frac{{2 \left({tex(x - a)}\right)}}{{{area(m - a)}}},\; {t[0]} \le x \le {t[1]}",
                    rf"f(x) = \frac{{2 \left({tex(b - x)}\right)}}{{{area(b - m)}}},\; {t[1]} \le x \le {t[2]}"]
        return [rf"X \sim \text{{PERT}}\left({t[0]},\, {t[1]},\, {t[2]}\right)", rf"X = {t[0]} + {_group(b - a)} \, B,\; B \sim \text{{Beta}}\left(\alpha,\, \beta\right)",
                rf"\alpha = 1+\frac{{{_group(m - a, '4')}}}{{{tex(b - a)}}},\; \beta = 1+\frac{{{_group(b - m, '4')}}}{{{tex(b - a)}}}"]
    return None
