"""Espérance écrite avec les variables du projet : E[X] = a² + b, et non 7.

Elle n'a pas besoin de la loi du résultat : la linéarité suffit pour une somme, l'indépendance pour un produit.
Un bloc simulé peut donc avoir une espérance exacte. Chaque formule est comparée au calcul numérique,
et abandonnée si elle ne donne pas la même valeur.
"""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations

import sympy as sp

from .derivation import Phi
from .engine import NUMBERS, OPAQUE, RV, NotExact, _is_event
from .formulas import condition, given_probability, num
from .laws import Discrete
from .literal import DB, HALF, BetaCdf, BetaInv, Letters, NormalInv, StudentInv, StudentCdf, _below, _bounds, _mass, _wrapped, meaning, moments, notes, size_of, tex, upper, values_of
from .literal import expectation as known_line
from .variables import to_sympy
from .writing import latex

MOST_TERMS, MOST_POWER, MOST_OPS = 40, 8, 90
PLAIN = ("detect", "tail")          # lois littérales qui sont des probabilités
ONE = sp.Integer(1)


class Unknown(Exception):
    """Pas de formule simple."""


FAILS = (Unknown, NotExact, ValueError, TypeError, ArithmeticError, AttributeError, IndexError, RecursionError)
MOST_STD_OPS = 22
MEAN_NOTE = r"\mathbb{E} : \text{la moyenne}"
BELL = r"\varphi(t) = \frac{1}{\sqrt{2\pi}} e^{-\frac{t^2}{2}}"


def _need(ok):
    if not ok:
        raise Unknown


def bell(x):
    return sp.exp(-x ** 2 / 2) / sp.sqrt(2 * sp.pi)


def _names(e):
    from .literal import _name
    return {s: s.name.strip("@") if s.name.startswith("@") else _name(s.name) for s in e.free_symbols}


@lru_cache(2048)
def _short(e):
    """La plus courte des deux écritures : telle quelle, ou simplifiée. En LaTeX."""
    _need(e.count_ops() <= MOST_OPS)
    e = e.xreplace({f: sp.Symbol(f"@{num(float(f))}@") for f in e.atoms(sp.Float)})
    plain = e
    # Développer (1 − x)^100 donnerait des centaines de termes énormes.
    huge = any(x.base.is_Add and x.exp.is_number and abs(x.exp) > MOST_POWER for x in e.atoms(sp.Pow))
    if not e.has(sp.Sum) and not huge:
        e = min((plain, sp.factor_terms(plain), sp.simplify(plain)), key=lambda x: x.count_ops())
    return latex(e, _names(e)).replace(r"\operatorname{polygamma}\left(0,", r"\psi\left(").replace(r"\psi^{\left(0\right)}", r"\psi")


def _root(var, env):
    """√var, avec les carrés sortis de la racine : (b − a)/√12. None si ce n'est pas un simple produit de puissances."""
    top, bottom, under, below = [ONE, ONE, ONE, ONE]          # hors racine (haut, bas), puis sous la racine
    for base, n in var.as_powers_dict().items():
        if not n.is_Integer or base.atoms(sp.Float):
            return None
        if base.is_Rational:
            under, below = under * base.p ** n if n > 0 else under * base.q ** -n, below * base.q ** n if n > 0 else below * base.p ** -n
            continue
        if (base.is_Add or n.is_even) and float(sp.N(base.subs(env))) < 0:
            base, under = -base, under if n.is_even else -under
        whole, left = base ** (abs(n) // 2), base ** (abs(n) % 2)
        top, bottom, under, below = (top * whole, bottom, under * left, below) if n > 0 else (top, bottom * whole, under, below * left)
    for k in range(2):          # √4 = 2
        c, rest = (under, below)[k].as_coeff_Mul()
        square = sp.sqrt(c)
        if c > 0 and square.is_Integer:
            top, bottom, under, below = (top * square, bottom, rest, below) if k == 0 else (top, bottom * square, under, rest)
    under, below = (min((x, sp.expand(x)), key=lambda x: x.count_ops()) for x in (under, below))
    write = lambda e: latex(e, _names(e))

    def side(out, root):
        out_text = "" if out == 1 else write(out)
        return (_wrapped(out_text) if out.is_Add and root != 1 else out_text) + ("" if root == 1 else (r" \, " if out_text else "") + rf"\sqrt{{{write(root)}}}") or "1"
    if under != 1 and below != 1:
        ratio = rf"\sqrt{{\frac{{{write(under)}}}{{{write(below)}}}}}"
        return ratio if top == bottom == 1 else (_wrapped(write(top)) if top.is_Add else write(top)) + r" \, " + ratio if bottom == 1 else rf"\frac{{{write(top)}}}{{{write(bottom)}}} \, {ratio}"
    above, lower = side(top, under), side(bottom, below)
    return above if lower == "1" else rf"\frac{{{above}}}{{{lower}}}"


def _quantile(law, p):
    """Quantile p d'une loi littérale."""
    if law[0] == "uniform":
        return law[1] + (law[2] - law[1]) * p
    if law[0] == "order" and sp.simplify(law[2] - law[3]) == 0 and law[1][0] in ("rayleigh", "gamma") and (law[1][0] == "rayleigh" or law[1][1] == 1):          # le plus petit garde la même famille
        law = (*law[1][:-1], law[1][-1] / law[2])
    e = upper(law, 1 - p)
    _need(e is not None)
    return e.replace(lambda x: isinstance(x, sp.log) and x.args[0].is_Rational and x.args[0] < 1, lambda x: -sp.log(1 / x.args[0]))


class Expected:
    def __init__(self, literal):
        self.literal, self.solver, self.memo, self.polys = literal, literal.solver, {}, {}
        self.answers, literal.expected = {}, self

    # --- ce que l'interface affiche --------------------------------------------
    def line(self, node, law):
        """{"tex", "value"} : l'espérance en fonction des variables ; {"tex": None} sans forme simple ; None si aucune n'intervient."""
        if node.dim:
            if not self.solver.iid(node):
                return None
            node, law = node[0], None
        env = values_of(node)
        if not env or node.op in ("metric", "versus", "detect") or node.op == "threshold" and not self.literal.law(node):
            return None
        try:
            e = self.mean(node)
            value = complex(sp.N(e.subs(env).doit()))
            if law is None:
                law = self.solver.law(node)
            self._check(value, law)
            known = self.literal.law(node)
            if known and known[0] in ("order", "dbgamma", "rice"):       # écritures habituelles, déjà soignées
                body = known_line(known, value.real).split(" = ", 1)[-1].rsplit(r" \approx ", 1)[0]
            elif node.op == "given" and not known and not self._unrelated(node) and (kept := self.kept(node)):
                body = kept[1](kept[2])
            else:
                body = _short(e)
        except FAILS:
            return {"tex": None}
        if body and (notes := self.notes(node, body)):
            return {"tex": body, "value": value.real, "note": notes[0]}
        return {"tex": body, "value": [value.real, value.imag] if node.is_complex else value.real} if body else {"tex": None}

    def spread(self, node, law, known):
        """{"std", "var", "median", "quantiles"} : chacun en fonction des variables, quand une forme simple existe.

        `known` : le résumé affiché, dont les nombres servent de contrôle."""
        if node.dim:
            if not self.solver.iid(node):
                return {}
            node = node[0]
            try:
                law = self.solver.law(node)
            except NotExact:
                return {}
            known = law.summary()
        if not values_of(node) or node.op in ("metric", "versus", "detect"):
            return {}
        out, std, error = {}, known.get("std"), known.get("std_error") or 0
        if std is not None:
            out["std"] = self._written(self.std, node, law, std, error)
            out["var"] = self._written(self.variance, node, law, std ** 2, 2 * std * error, squared=True)
        errors = known.get("quantile_errors") or [0] * 5
        cuts = [] if node.is_complex else [self._written(lambda n, p=p: self.quantile(n, sp.Rational(str(p))), node, law, value, e) for (p, value), e in zip(known.get("quantiles") or [], errors)]
        if cuts:
            out["median"] = cuts[2]
            out["quantiles"] = cuts if any(cuts[:2] + cuts[3:]) else None
        return {k: v for k, v in out.items() if v}

    def _written(self, way, node, law, value, error, squared=False):
        try:
            e, body, notes = way(node)
            if not e.free_symbols:
                return None
            got = complex(sp.N(e.subs(values_of(node)).doit()))
            scale = float(law.std) ** (2 if squared else 1)
            _need(math.isfinite(value) and abs(got.imag) < 1e-9 * max(1, abs(got.real)))
            _need(abs(got.real - value) <= (1e-4 * max(scale if math.isfinite(scale) else 0, abs(value), 1e-300) if law.exact else 6 * (error or 0)))
            return {"tex": body or _short(e), "value": got.real} | ({"notes": notes} if notes else {})
        except FAILS:
            return None

    def std(self, node):
        """(écart-type, son écriture si elle est à part, notes)."""
        var, body, notes = self.variance(node)
        if body:
            return sp.sqrt(var), rf"\sqrt{{{body}}}", notes
        e = sp.sqrt(min((var, factored := sp.factor(var)), key=lambda x: x.count_ops()))
        return e, _root(factored, values_of(node)), []

    def variance(self, node):
        """(variance, son écriture si elle est à part, notes)."""
        if node.op == "given" and not self.literal.law(node):
            return self.variance(node.inputs[0]) if self._unrelated(node) else self._kept_variance(node)
        if _is_event(node):
            p = sp.factor_terms(self.mean(node))
            return p * (1 - p), rf"{_short(p)} \left(1 - {_short(p)}\right)" if p.count_ops() < 8 and not p.is_Add else r"P \left(1 - P\right)", []
        law = self.literal.law(node)
        if law and law[0] == "order" and law[1][0] == "uniform":
            (_, a, b), n, k = law[1:]
            var = (b - a) ** 2 * k * (n - k + 1) / ((n + 1) ** 2 * (n + 2))
        elif law and law[0] not in (*PLAIN, "order"):
            var = moments(law)[1]
        else:
            var = self.power(node, sp.Integer(2)) - self.mean(node) ** 2
        var = sp.simplify(var)
        if sp.factor(var).count_ops() > MOST_STD_OPS:          # trop long à lire : on passe par la moyenne
            square = self.raw(law, sp.Integer(2), values_of(node)) if law and law[0] not in PLAIN else self.power(node, sp.Integer(2))
            return var, rf"{_short(square)} - \mathbb{{E}}^{{2}}", [MEAN_NOTE]
        return var, None, []

    def _kept_variance(self, node):
        law, (low, high), outside, link = self._region(node)
        _need(not link and not outside)
        if law[0] == "uniform":
            return ((law[2] if high is None else high) - (law[1] if low is None else low)) ** 2 / 12, None, []
        if law[0] == "gamma" and law[1] == 1 and high is None:
            return law[2] ** 2, None, []
        _need(law[0] == "normal" and None in (low, high))
        m, v, cut, e = law[1], law[2], high if low is None else low, self.kept(node)[0]
        gap = lambda c: r"\mathbb{E}" if c == 0 else r"\left(\mathbb{E} - " + (_wrapped(tex(c)) if "+" in tex(c) or "-" in tex(c) else tex(c)) + r"\right)"
        return v - (e - m) * (e - cut), rf"{tex(v)} - {gap(m)} {gap(cut)}", [MEAN_NOTE]

    def quantile(self, node, p):
        """(valeur sous laquelle on tombe avec la probabilité p, son écriture, notes)."""
        e = self.below(node, p).subs(NormalInv(HALF), 0)
        shown, told = e, []
        for inverse in sorted(e.atoms(NormalInv, StudentInv), key=str):          # Φ⁻¹(0,95) s'écrit 1,645 : c'est un nombre
            if inverse.free_symbols:
                continue
            value, *args, q = float(sp.N(inverse)), *inverse.args
            size = num(abs(value))
            shown = shown.subs(inverse, (-1 if value < 0 else 1) * sp.Symbol(f"@{size}@", positive=True))
            name = r"\Phi" if not args else f"F_{{{tex(args[0])}}}"
            told.append(rf"{size} = {name}^{{-1}}\left({num(float(max(q, 1 - q)))}\right)")
        return e, _short(shown) if told else None, [*told, *notes(shown)]

    def below(self, node, p):
        """La valeur sous laquelle on tombe avec la probabilité p, un nombre."""
        law = self.literal.law(node)
        if law and law[0] == "student":
            return law[2] + (law[3] * StudentInv(law[1], 1 - p) if p != HALF else 0)
        if law:
            return _quantile(law, p)
        if node.op == "given":
            return self.below(node.inputs[0], p) if self._unrelated(node) else self._kept_below(node, p)
        source = node.inputs[0] if node.op == "component" else node
        if source.symbols:
            return self._symbolic_below(source, *source.symbols, p)
        poly = {m: c for m, c in self.poly(node).items() if c != 0}
        start = poly.pop((), sp.Integer(0))
        _need(poly)
        if len(poly) == 1:
            ((m, c),) = poly.items()
            if len(m) == 1 and m[0][0] is not node:         # c Xʳ + une constante : l'ordre est gardé, ou renversé
                n, r = m[0]
                up = float(sp.N(c.subs(values_of(node)))) * float(r) > 0
                _need((r == 1 or self.positive(n)) and (up or not isinstance(self.solver.law(n), Discrete)))
                return start + c * self.below(n, p if up else 1 - p) ** r
        # Somme de lois indépendantes, chacune symétrique : la médiane est la moyenne.
        _need(p == HALF and all(len(m) == 1 and m[0][1] == 1 and self.even(m[0][0]) for m in poly))
        self.monomial({m[0][0]: ONE for m in poly})
        return self.mean(node)

    def even(self, node):
        """Loi continue et symétrique autour de sa moyenne."""
        law = self.literal.law(node)
        return bool(law) and law[0] in ("normal", "uniform", "student")

    def _kept_below(self, node, p):
        law, (low, high), outside, link = self._region(node)
        _need(not link and not outside)
        if law[0] == "uniform":
            a, b = law[1] if low is None else low, law[2] if high is None else high
            return a + (b - a) * p
        if law[0] == "gamma" and law[1] == 1 and high is None:
            return low + law[2] * sp.log(1 / (1 - p))
        over = lambda c, edge: edge if c is None else 1 - self.cdf(law, c)          # probabilité de dépasser chaque borne
        e = upper(law, (1 - p) * over(low, 1) + p * over(high, 0))
        _need(e is not None)
        return e

    def _symbolic_below(self, source, name, args, q):
        p = list(map(to_sympy, args))
        late = lambda x: float(sp.N(x.subs(values_of(source)))) >= 0
        if name == "gumbel":
            return p[0] - p[1] * sp.log(sp.log(1 / q))
        if name == "gev":
            return p[0] + p[1] * (sp.log(1 / q) ** -p[2] - 1) / p[2]
        if name == "quantiles":
            _need(q == HALF)
            return p[1]
        if name == "beta":
            return BetaInv(*p, q)
        if name == "die":
            return sp.ceiling(p[0] * q)
        if name == "geom":
            return sp.ceiling(sp.log(1 / (1 - q)) / -sp.log(1 - p[0]))
        _need(name == "triangle")
        a, c, b = p
        return a + sp.sqrt(q * (b - a) * (c - a)) if late((c - a) - q * (b - a)) else b - sp.sqrt((1 - q) * (b - a) * (b - c))          # de quel côté du sommet

    @staticmethod
    def _check(value, law):
        got, std = complex(law.mean), float(law.std)
        _need(math.isfinite(abs(got)) and math.isfinite(abs(value)))
        # `std` d'une queue très lourde ne se mesure pas bien : la formule n'est alors pas vérifiable
        margin = 1e-4 * max(std if math.isfinite(std) else 0, abs(got), 1e-300) if law.exact else 6 * std / math.sqrt(len(law.samples)) + 1e-9 * abs(got)
        _need(math.isfinite(margin) and abs(value - got) <= margin)

    # --- calcul ----------------------------------------------------------------
    def mean(self, node):
        if node not in self.memo:
            self.memo[node] = None
            try:
                self.memo[node] = self._mean(node)
            except (Unknown, NotExact):
                pass
        _need(self.memo[node] is not None)
        return self.memo[node]

    def _mean(self, node):
        law = self.literal.law(node)
        if law and law[0] not in PLAIN:
            return self.raw(law, ONE, values_of(node))
        return self.total(self.poly(node))

    def total(self, poly):
        """Espérance d'un polynôme en variables aléatoires."""
        return sp.Add(*(c * self.monomial(dict(m)) for m, c in poly.items()))

    def monomial(self, powers):
        # Les facteurs doivent être indépendants : aucun tirage commun.
        leaves = [self.leaves(n) for n in powers]
        for a, b in combinations(leaves, 2):
            _need(not any(x is y and (i is None or j is None or i == j) for x, i in a for y, j in b))
        return sp.Mul(*(self.moment(n, r) for n, r in powers.items()))

    def leaves(self, node):
        """Tirages de départ : (source, None), ou (vecteur, i) pour un élément indépendant des autres."""
        out, todo, seen = set(), [node], set()
        while todo:
            n = todo.pop()
            if n in seen or n.op in NUMBERS:
                continue
            seen.add(n)
            if n.op == "component" and n.inputs[0].op in ("source", *OPAQUE):
                out.add((n.inputs[0], n.params["i"] if self.solver.iid(n.inputs[0]) else None))
            elif n.op == "source" or n.op in OPAQUE:
                if not self.point(n):
                    out.add((n, None))
            else:
                todo.extend(n.inputs)
        return out

    @staticmethod
    def point(n):
        return n.op == "source" and isinstance(n.params["law"], Discrete) and n.params["law"].is_point

    def poly(self, node):
        """{((bloc, puissance), …): coefficient}."""
        if node not in self.polys:
            self.polys[node] = self._poly(node)
        return self.polys[node]

    def _poly(self, node):
        law, op = self.literal.law(node), node.op
        if law and law[0] == "const":
            return {(): law[1]}
        if self.point(node):
            return {(): to_sympy(float(node.params["law"].values[0]))}
        if op in ("add", "sub"):
            out = {}
            for k, i in enumerate(node.inputs):
                for m, c in self.poly(i).items():
                    out[m] = out.get(m, 0) + (-c if op == "sub" and k else c)
            _need(len(out) <= MOST_TERMS)
            return out
        if op in ("mul", "div"):
            out = self.poly(node.inputs[0])
            for i in node.inputs[1:]:
                p = self.poly(i)
                if op == "div":
                    _need(len(p) == 1)
                    (m, c), = p.items()
                    p = {tuple((n, -r) for n, r in m): 1 / c}
                out = self.times(out, p)
            return out
        if op == "apply":
            f, p = node.params["f"], self.poly(node.inputs[0])
            if f == "square":
                return self.times(p, p)
            if len(p) == 1 and f in ("sqrt", "abs") and not node.inputs[0].is_complex:
                (m, c), = p.items()
                if all(self.positive(n) for n, _ in m) and float(sp.N(c.subs(values_of(node)))) > 0:
                    return {tuple((n, r * (HALF if f == "sqrt" else 1)) for n, r in m): sp.sqrt(c) if f == "sqrt" else c}
        return {((node, ONE),): ONE}

    @staticmethod
    def times(p, q):
        out = {}
        for m, c in p.items():
            for n, d in q.items():
                powers = dict(m)
                for a, r in n:
                    powers[a] = powers.get(a, 0) + r
                key = tuple(sorted(((a, r) for a, r in powers.items() if r != 0), key=lambda x: id(x[0])))
                _need(all(abs(r) <= MOST_POWER for _, r in key))
                out[key] = out.get(key, 0) + c * d
        _need(len(out) <= MOST_TERMS)
        return out

    def positive(self, node):
        try:
            law = self.solver.law(node)
        except NotExact:
            return False
        return float(law.values.min() if isinstance(law, Discrete) else law.lo) >= 0

    # --- un seul bloc, à la puissance r ----------------------------------------
    def moment(self, node, r):
        if node.op == "apply" and not node.is_complex and node.inputs[0].is_complex:
            return self.from_complex(node, r)
        if _is_event(node) and not (node.op == "source" and not node.symbols):
            _need(r > 0)
            return self.chance(node)
        law = self.literal.law(node)
        if law:
            return self.raw(law, r, values_of(node))
        source = node.inputs[0] if node.op == "component" else node
        if source.symbols:
            return self.symbolic(*source.symbols, r)
        way = getattr(self, "_" + node.op, None)
        if way:
            try:
                return way(node, r)
            except Unknown:
                pass
        _need(not values_of(node) and not node.is_complex and r in (1, 2))      # aucune variable ici : un nombre
        law = self.solver.law(node)
        mean, std = float(law.mean), float(law.std)
        _need(math.isfinite(mean) and math.isfinite(std))
        return sp.Float(mean if r == 1 else mean ** 2 + std ** 2)

    def raw(self, law, r, env):
        """E[Xʳ] d'une loi littérale."""
        kind, *p = law
        real = lambda e: float(sp.N(sp.sympify(e).subs(env)))
        whole = r.is_Integer and r >= 0
        if kind == "const":
            return p[0] ** r
        if kind == "tail":
            return self.beyond(law, env)
        if kind == "normal":
            _need(whole)
            return sp.Add(*(sp.binomial(r, 2 * j) * sp.factorial2(2 * j - 1) * p[1] ** j * p[0] ** (r - 2 * j) for j in range(int(r) // 2 + 1)))
        if kind == "gamma":
            _need(real(p[0] + r) > 0)
            return p[1] ** r * (sp.Mul(*(p[0] + j for j in range(int(r)))) if whole else 1 / (p[0] - 1) if r == -1 else sp.gamma(p[0] + r) / sp.gamma(p[0]))
        if kind == "rayleigh":
            _need(r > -2)
            return p[0] ** (r / 2) * sp.gamma(1 + r / 2)
        if kind == "weibull":
            _need(real(1 + r / p[0]) > 0)
            return p[1] ** r * sp.gamma(1 + r / p[0])
        if kind == "lognormal":
            return sp.exp(r * p[0] + r ** 2 * p[1] / 2)
        if kind == "nakagami" and r != 1:
            return self.raw(("gamma", p[0], p[1] / p[0]), r / 2, env)
        if kind == "k" and r != 1:
            _need(r > -2)
            return sp.gamma(1 + r / 2) * self.raw(("gamma", p[0], p[1] / p[0]), r / 2, env)
        if kind == "uniform":
            a, b = p
            if whole:
                return sp.Add(*(a ** i * b ** (r - i) for i in range(int(r) + 1))) / (r + 1)
            _need(real(a) > 0 or real(a) == 0 and r > -1)
            return sp.log(b / a) / (b - a) if r == -1 else (b ** (r + 1) - a ** (r + 1)) / ((r + 1) * (b - a))
        if kind == "rice" and whole and r % 2 == 0:
            return self.raw(("ncx2", ONE, p[0] ** 2, p[1]), r / 2, env)
        if kind == "order":
            return self.ranked(*p, r)
        if kind in ("circle", "noisy", "cn"):
            _need(whole)
            return p[0] ** r if kind == "cn" else sp.Integer(0)
        _need(r in (1, 2) and kind != "detect")
        if kind == "student":
            _need(real(p[0]) > r)
        mean, var = moments(law)
        return mean if r == 1 else mean ** 2 + var

    def ranked(self, inner, n, k, r):
        """Le k-ième plus grand de n tirages."""
        kind, *p = inner
        if sp.simplify(n - k) == 0:         # le plus petit
            if kind == "gamma" and p[0] == 1:
                return self.raw(("gamma", ONE, p[1] / n), r, {})
            if kind == "rayleigh":
                return self.raw(("rayleigh", p[0] / n), r, {})
            if kind == "weibull":
                return self.raw(("weibull", p[0], p[1] * n ** (-1 / p[0])), r, {s: 1 for s in p[0].free_symbols})
        _need(r == 1)
        if kind == "gamma" and p[0] == 1:
            j = sp.Symbol("j", integer=True, positive=True)
            return p[1] * (sp.Add(*(sp.Rational(1, i) for i in range(int(k), int(n) + 1))) if n.is_Integer and k.is_Integer and n <= 50 else sp.Sum(1 / j, (j, k, n)))
        _need(kind == "uniform")
        return p[0] + (p[1] - p[0]) * (n - k + 1) / (n + 1)

    @staticmethod
    def symbolic(name, args, r):
        """Lois de départ qui n'ont pas de formule littérale complète."""
        p = list(map(to_sympy, args))
        whole = r.is_Integer and r > 0
        if name == "discrete":
            values, probs = p[:len(p) // 2], p[len(p) // 2:]
            _need(whole)
            mass = sp.simplify(sp.Add(*probs))
            return sp.Add(*(v ** r * q for v, q in zip(values, probs))) / mass
        if name == "beta":
            _need(whole)
            return sp.Mul(*((p[0] + j) / (p[0] + p[1] + j) for j in range(int(r))))
        _need(r == 1 or r == 2 and name in ("die", "binom", "poisson", "geom"))
        if name == "geom":
            return 1 / p[0] if r == 1 else (2 - p[0]) / p[0] ** 2
        if name == "die":
            return (p[0] + 1) / 2 if r == 1 else (p[0] + 1) * (2 * p[0] + 1) / 6
        if name == "binom":
            return p[0] * p[1] if r == 1 else p[0] * p[1] * (1 - p[1]) + p[0] ** 2 * p[1] ** 2
        if name == "poisson":
            return p[0] if r == 1 else p[0] + p[0] ** 2
        if name == "gumbel":
            return p[0] + sp.EulerGamma * p[1]
        if name == "gev":
            return p[0] + p[1] * (sp.gamma(1 - p[2]) - 1) / p[2]
        if name == "pert":
            return (p[0] + 4 * p[1] + p[2]) / 6
        if name == "triangle":
            return sp.Add(*p) / 3
        _need(name == "quantiles")
        return p[1] + (p[0] + p[2] - 2 * p[1]) / (sp.Rational(8, 5) * sp.log(9))

    def from_complex(self, node, r):
        """Module carré, partie réelle ou imaginaire d'une somme de complexes indépendants."""
        law = self.literal.law(node)
        if law:
            return self.raw(law, r, values_of(node))
        x, f = node.inputs[0], node.params["f"]
        _need(r == 1 and f in ("abs2", "real", "imag"))
        if f != "abs2":
            return self.mean(x) if f == "real" else sp.Integer(0)       # toutes les constantes littérales sont réelles
        p = self.poly(x)
        _need(all(sum(k for _, k in m) <= 1 for m in p))
        parts = [(m[0][0], c) for m, c in p.items() if m]
        self.monomial({n: ONE for n, _ in parts})       # refuse les tirages communs
        laws = [self.literal.law(n) for n, _ in parts]
        _need(all(laws))
        return self.mean(x) ** 2 + sp.Add(*(c ** 2 * moments(l)[1] for (_, c), l in zip(parts, laws)))

    # --- probabilités ----------------------------------------------------------
    def chance(self, node):
        if node.op == "source":
            if node.symbols:
                return self.symbolic(*node.symbols, ONE)
            return to_sympy(float(node.params["law"].mean))
        if node.op == "sub":
            return 1 - self.chance(node.inputs[1])
        if node.op in ("gt", "ge"):
            return self.compared(*node.inputs)
        _need(node.op in ("kth", "mul"))
        xs, k = node.inputs, node.params["k"] if node.op == "kth" else len(node.inputs)
        if len(xs) == 1:
            return self.chance(xs[0])
        try:
            self.monomial({x: ONE for x in xs})
        except Unknown:
            return self.outside(xs, k)
        ps = [self.chance(x) for x in xs]
        if k == len(xs):
            return sp.Mul(*ps)
        if k == 1:
            return 1 - sp.Mul(*(1 - p for p in ps))
        _need(len(xs) <= 4)
        return sp.Add(*(sp.Mul(*(p if i in s else 1 - p for i, p in enumerate(ps))) for j in range(k, len(xs) + 1) for s in combinations(range(len(xs)), j)))

    def outside(self, xs, k):
        """X < bas ou X > haut, avec bas < haut : les deux cas s'excluent. Et bas < X < haut, le contraire."""
        _need(len(xs) == 2 and all(x.op in ("gt", "ge") for x in xs))
        low = next((x for x in xs if self.point(x.inputs[0])), None)        # (seuil > X)
        high = next((x for x in xs if self.point(x.inputs[1])), None)       # (X > seuil)
        _need(low is not None and high is not None and low.inputs[1] is high.inputs[0])
        a, b = (float(n.params["law"].values[0]) for n in (low.inputs[0], high.inputs[1]))
        p = self.chance(low) + self.chance(high)
        _need(a < b if k == 1 else a > b)
        return p if k == 1 else p - 1

    def compared(self, a, b):
        """P(a > b)."""
        gap = self.literal.law(RV("sub", (a, b)))
        if gap and gap[0] == "normal":
            return Phi(gap[1] / sp.sqrt(gap[2]))
        la, lb = self.literal.law(a), self.literal.law(b)
        _need(la and lb)
        env = values_of(a) | values_of(b)
        if "const" in (la[0], lb[0]):
            above = lb[0] == "const"
            x, l, s = (a, la, lb[1]) if above else (b, lb, la[1])
            low = float(self.solver.law(x).cdf(float(sp.N(s.subs(env)))))
            _need(0 < low < 1)          # hors du support, la formule ne vaut plus
            F = self.cdf(l, s)
            return 1 - F if above else F
        self.monomial({a: ONE, b: ONE})
        _need(la[0] == lb[0] == "gamma" and la[1] == lb[1] == 1)
        return la[2] / (la[2] + lb[2])

    def beyond(self, law, env):
        _, l, s, above = law
        F = self.cdf(l, s)
        return 1 - F if above else F

    def cdf(self, l, s):
        kind, *p = l
        if kind == "normal":
            return Phi((s - p[0]) / sp.sqrt(p[1]))
        if kind == "lognormal":
            return Phi((sp.log(s) - p[0]) / sp.sqrt(p[1]))
        if kind == "gamma":
            return 1 - sp.exp(-s / p[1]) if p[0] == 1 else sp.lowergamma(p[0], s / p[1]) / sp.gamma(p[0])
        if kind == "rayleigh":
            return 1 - sp.exp(-s ** 2 / p[0])
        if kind == "weibull":
            return 1 - sp.exp(-(s / p[1]) ** p[0])
        if kind == "nakagami":
            return self.cdf(("gamma", p[0], p[1] / p[0]), s ** 2)
        if kind == "uniform":
            return (s - p[0]) / (p[1] - p[0])
        if kind == "dbgamma":
            return self.cdf(("gamma", *p), 10 ** (s / 10))
        _need(kind == "order" and (p[2] == 1 or sp.simplify(p[1] - p[2]) == 0))
        F = self.cdf(p[0], s)
        return F ** p[1] if p[2] == 1 else 1 - (1 - F) ** p[1]

    # --- blocs, à la puissance r -----------------------------------------------
    def power(self, node, r):
        """E[nodeʳ]."""
        if r == 1:
            return self.mean(node)
        p = self.poly(node)
        if r.is_Integer and r > 0:
            out = p
            for _ in range(int(r) - 1):
                out = self.times(out, p)
            return self.total(out)
        _need(len(p) == 1)
        (m, c), = p.items()
        return c ** r * self.monomial({n: k * r for n, k in m})

    def _where(self, node, r):
        cond, a, b = node.inputs
        _need(_is_event(cond))
        for x in (a, b):
            if not self.point(x):
                self.monomial({cond: ONE}) if x is cond else None
                _need(not {l for l, _ in self.leaves(cond)} & {l for l, _ in self.leaves(x)})
        p = self.chance(cond)
        return p * self.power(a, r) + (1 - p) * self.power(b, r)

    def _compound(self, node, r):
        _need(r == 1)
        return self.mean(node.inputs[0]) * self.mean(node.inputs[1])

    def _repeat(self, node, r):
        return self.gathered(node.inputs[0], node.params["agg"], *map(to_sympy, node.literal[1]), r)

    def _reduce(self, node, r):
        x = node.inputs[0]
        if not self.solver.iid(x):
            _need(r == 1 and node.params["agg"] in ("sum", "mean") and x.dim <= 12)
            out = sp.Add(*(self.mean(x[i]) for i in range(x.dim)))
            return out / x.dim if node.params["agg"] == "mean" else out
        return self.gathered(x[0], node.params["agg"], to_sympy(size_of(x)), to_sympy(node.literal[1][0]), r)

    def _component(self, node, r):
        x = node.inputs[0]
        _need(x.op == "repeat")
        return self.gathered(x.inputs[0][node.params["i"]], x.params["agg"], *map(to_sympy, x.literal[1]), r)

    def gathered(self, x, agg, n, k, r):
        if agg in ("sum", "mean"):
            scale = 1 if agg == "sum" else n ** -r
            if r == 1:
                return scale * n * self.mean(x)
            _need(r == 2)
            return scale * (n * self.power(x, r) + n * (n - 1) * self.mean(x) ** 2)
        _need(agg in ("kth_largest", "kth_smallest"))
        k = k if agg == "kth_largest" else sp.simplify(n - k + 1)
        if _is_event(x):
            p = self.chance(x)
            _need(k == 1 or k == n)
            return p ** n if k == n else 1 - (1 - p) ** n
        law = self.literal.law(x)
        _need(law)
        return self.ranked(law, n, k, r)

    def _kth(self, node, r):
        """Le plus grand ou le plus petit de plusieurs blocs."""
        xs, k = node.inputs, node.params["k"]
        if r == 2 and len(xs) == 2 and (gap := self.literal.law(RV("sub", tuple(xs)))) and gap[0] == "normal":          # formule de Clark, au carré
            s, (a, b) = sp.sqrt(gap[2]), xs
            z = (gap[1] if k == 1 else -gap[1]) / s
            return self.power(a, r) * Phi(z) + self.power(b, r) * Phi(-z) + (1 if k == 1 else -1) * (self.mean(a) + self.mean(b)) * s * bell(z)
        _need(r == 1)
        if len(xs) == 1:
            return self.mean(xs[0])
        laws = [self.literal.law(x) for x in xs]
        if all(l and l[0] == "gamma" and l[1] == 1 for l in laws) and k in (1, len(xs)):
            self.monomial({x: ONE for x in xs})
            rates = [1 / l[2] for l in laws]
            if k == len(xs):
                return 1 / sp.Add(*rates)
            _need(len(xs) <= 4)
            return sp.Add(*((-1) ** (j + 1) / sp.Add(*s) for j in range(1, len(xs) + 1) for s in combinations(rates, j)))
        _need(len(xs) == 2)
        a, b = xs
        gap = self.literal.law(RV("sub", (a, b)))
        if gap and gap[0] == "normal":          # formule de Clark, entrées liées comprises
            s = sp.sqrt(gap[2])
            z = gap[1] / s
            most = self.mean(a) * Phi(z) + self.mean(b) * Phi(-z) + s * bell(z)
            least = self.mean(a) * Phi(-z) + self.mean(b) * Phi(z) - s * bell(z)
            return most if k == 1 else least
        if laws[0] and laws[0][0] == "const":
            (a, b), laws = (b, a), laws[::-1]
        _need(all(laws) and laws[1][0] == "const")
        l, c = laws[0], laws[1][1]
        cut = float(sp.N(c.subs(values_of(node))))
        x = self.solver.law(a)
        _need(x.lo < cut < x.hi)
        if l[0] == "gamma" and l[1] == 1:
            over = l[2] * sp.exp(-c / l[2])             # E[max(X − c, 0)]
        elif l[0] == "uniform":
            over = (l[2] - c) ** 2 / (2 * (l[2] - l[1]))
        else:
            raise Unknown
        return c + over if k == 1 else self.mean(a) - over

    def _apply(self, node, r):
        x, f = node.inputs[0], node.params["f"]
        _need(r == 1 and not x.is_complex)
        law = self.literal.law(x)
        if f == "abs":
            _need(law and law[0] == "normal")
            m, s = law[1], sp.sqrt(law[2])
            return 2 * s * bell(m / s) + (m * (2 * Phi(m / s) - 1) if m != 0 else 0)
        if f == "exp":
            out, env = ONE, values_of(x)
            p = self.poly(x)
            self.monomial({n: ONE for m in p for n, _ in m})
            for m, c in p.items():
                _need(len(m) <= 1 and all(k == 1 for _, k in m))
                out *= self.grown(m[0][0], c, env) if m else sp.exp(c)
            return out
        _need(f in ("log", "db", "db20"))
        p = self.poly(x)
        _need(len(p) == 1)
        (m, c), = p.items()
        out = sp.log(c) + sp.Add(*(k * self.logged(n) for n, k in m))
        return out * (1 if f == "log" else DB if f == "db" else 2 * DB)

    def grown(self, node, c, env):
        """E[exp(c X)]."""
        law = self.literal.law(node)
        real = lambda e: float(sp.N(sp.sympify(e).subs(env)))
        if law and law[0] == "normal":
            return sp.exp(c * law[1] + c ** 2 * law[2] / 2)
        if law and law[0] == "gamma":
            _need(real(c * law[2]) < 1)
            return (1 - c * law[2]) ** -law[1]
        if law and law[0] == "uniform":
            return (sp.exp(c * law[2]) - sp.exp(c * law[1])) / (c * (law[2] - law[1]))
        _need(node.symbols and node.symbols[0] in ("poisson", "binom", "discrete"))
        p = list(map(to_sympy, node.symbols[1]))
        if node.symbols[0] == "poisson":
            return sp.exp(p[0] * (sp.exp(c) - 1))
        if node.symbols[0] == "binom":
            return (1 - p[1] + p[1] * sp.exp(c)) ** p[0]
        half = len(p) // 2
        return sp.Add(*(q * sp.exp(c * v) for v, q in zip(p[:half], p[half:]))) / sp.simplify(sp.Add(*p[half:]))

    def logged(self, node):
        """E[ln X]."""
        law = self.literal.law(node)
        if not law:
            _need(node.symbols and node.symbols[0] == "beta")
            a, b = map(to_sympy, node.symbols[1])
            return sp.digamma(a) - sp.digamma(a + b)
        kind, *p = law
        if kind == "gamma":
            return sp.log(p[1]) + (-sp.EulerGamma if p[0] == 1 else sp.digamma(p[0]))
        if kind == "lognormal":
            return p[0]
        if kind == "weibull":
            return sp.log(p[1]) - sp.EulerGamma / p[0]
        if kind == "rayleigh":
            return (sp.log(p[0]) - sp.EulerGamma) / 2
        _need(kind == "uniform" and self.positive(node))
        return (p[1] * sp.log(p[1]) - p[0] * sp.log(p[0])) / (p[1] - p[0]) - 1

    def _unrelated(self, node):
        """La condition ne change rien à X."""
        return self.solver.how.get(tuple(node.inputs), (None,))[0] == "free"

    def _given(self, node, r):
        """X sachant une condition qui garde un intervalle, ou ce qui est en dehors."""
        _need(r == 1)
        if self._unrelated(node):
            return self.mean(node.inputs[0])
        return self.kept(node)[0]

    def kept(self, node):
        """(espérance, écriture à partir de P(condition), P(condition) écrite avec les variables)."""
        x, cond = node.inputs
        letters = Letters(self.literal, None)
        if count := letters.count(node):
            c = condition(node, self.solver, letters.read)[0]
            return count.mean(), count.line, count.mass() if count.name == "geom" else f"P({c})"
        try:
            return self._kept_alone(node)
        except Unknown:
            answer = self.other(node)
            _need(answer)
            c = condition(node, self.solver, letters.read)[0]
            return answer.mean, answer.line, answer.mass if answer.mass and not answer.long and len(answer.mass) < 90 and "sum" not in answer.mass else f"P({c})"

    def other(self, node):
        """X sachant une condition sur un autre bloc : voir `others` ; None sans formule."""
        if node not in self.answers:
            from . import others
            self.answers[node] = None
            try:
                answer = others.solve(self, node)
                p = given_probability(node, self.solver)
                if answer.chance is not None and p is not None and p > 1e-4:
                    _need(abs(float(sp.N(answer.chance.subs(values_of(node)))) - p) <= 1e-4 * p)
                self.answers[node] = answer
            except FAILS:
                pass
        return self.answers[node]

    def _kept_alone(self, node):
        law, ends, outside, link = self._region(node)
        e, line = _truncated(law, *ends, outside, link)
        return e, line, _mass(law, *ends, outside)

    def _region(self, node):
        """(loi, bornes gardées, en dehors ?, lien) : condition sur X lui-même, ou lois toutes normales."""
        x, cond = node.inputs
        s = _about(cond, self.literal)
        if s is not x and (_bounds(cond, x, self.literal) or _bounds(cond, x, self.literal, no=True)):          # la condition porte sur a X + b
            s = x
        if s is x:
            law, link = self.literal.base(x), None
        else:                       # la condition porte sur une autre loi normale, liée à X
            own, other = self.literal._form(x), self._gap_form(cond) if s is None else self.literal._form(s)
            _need(own and other and own[0] and other[0])
            laws = {n: self.literal.law(n) for n in {*own[0], *other[0]}}
            _need(all(l[0] == "normal" for l in laws.values()))
            mean = lambda f: sp.simplify(f[1] + sp.Add(*(k * laws[n][1] for n, k in f[0].items())))
            law = ("normal", mean(other), sp.simplify(sp.Add(*(k ** 2 * laws[n][2] for n, k in other[0].items()))))
            _need(law[2] != 0)
            link = mean(own), sp.simplify(sp.Add(*(k * other[0].get(n, 0) * laws[n][2] for n, k in own[0].items())) / sp.sqrt(law[2]))
            _need(link[1] != 0)
        _need(law)
        if s is None:
            ends, outside = (sp.Integer(0), None), False
        else:
            ends, outside = _bounds(cond, s, self.literal), False
            if not ends:
                ends, outside = _bounds(cond, s, self.literal, no=True), True
            _need(ends and not (outside and None in ends))
            inside = self.solver.law(s)
            low, high, outside = _clip(*ends, outside, inside.lo, inside.hi, values_of(node))
            ends = low, high
        _need(ends != (None, None))
        return law, ends, outside, link

    def _gap_form(self, cond):
        """A − B, pour la condition A > B."""
        _need(cond.op in ("gt", "ge"))
        a, b = map(self.literal._form, cond.inputs)
        _need(a and b)
        gap = dict(a[0])
        for n, k in b[0].items():
            gap[n] = gap.get(n, 0) - k
        return {n: k for n, k in gap.items() if k != 0}, a[1] - b[1]

    def step(self, node, law, c):
        """Lignes de l'étape « Moyenne » d'une loi conditionnelle, avec P(c) ; None sans formule."""
        try:
            e, line, _ = self.kept(node)
            if not values_of(node):
                return None
            self._check(complex(sp.N(e.subs(values_of(node)))), law)
        except FAILS:
            return None
        body = line(f"P({c})")
        return body, self.notes(node, body)

    def notes(self, node, body):
        """Sens des lettres qui ne viennent pas du projet."""
        if self.answers.get(node):
            return self.answers[node].notes or ([BELL] if r"\varphi" in body else [])
        count = Letters(self.literal, None).count(node) if node.op == "given" else None
        base = self.literal.base(node.inputs[0]) if node.op == "given" and not count else None
        if base and base[0] in ("student", "beta"):
            return meaning(base, density=True)
        return [BELL] if r"\varphi" in body else [count.note()] if count and count.note() else []


def _clip(low, high, outside, lo, hi, env):
    """Bornes utiles : on oublie celles qui sont hors du support."""
    low = low if low is not None and float(sp.N(low.subs(env))) > lo else None
    high = high if high is not None and float(sp.N(high.subs(env))) < hi else None
    if outside and None in (low, high):         # un des deux côtés est vide
        low, high, outside = high, low, False
    _need((low, high) != (None, None))
    return low, high, outside


def _about(cond, solver):
    """Le bloc comparé à des seuils fixes ; None pour A > B."""
    found, todo = [], [cond]
    while todo:
        n = todo.pop()
        if n.op in ("gt", "ge"):
            sides = [i for i in n.inputs if (solver.law(i) or ("",))[0] != "const"]
            if len(sides) == 2 and n is cond:
                return None
            _need(len(sides) == 1)
            found += sides
        elif n.op in ("kth", "mul") or n.op == "sub" and (solver.law(n.inputs[0]) or ("", 0))[1] == 1:
            todo += n.inputs if n.op != "sub" else n.inputs[1:]
        else:
            raise Unknown
    _need(all(n is found[0] for n in found))
    return found[0]


def _truncated(l, low, high, outside, link=None):
    """Espérance d'une loi gardée entre deux bornes (None : pas de borne), ou en dehors.

    Rend l'expression, et son écriture à partir de P, la probabilité de la condition.
    `link` = (moyenne de X, covariance / écart-type) quand la condition porte sur une autre loi normale que X."""
    kind, *p = l

    def between(above, below=None):
        """Mesure de la zone gardée : `above(c)` mesure ce qui dépasse c, `below(c)` le reste."""
        below = below or (lambda c: 1 - above(c))
        return below(low) + above(high) if outside else above(low) if high is None else below(high) if low is None else above(low) - above(high)
    if kind == "normal":
        s = sp.sqrt(p[1])
        mean, slope = link or (p[0], s)
        z = lambda c: (c - p[0]) / s
        P = between(lambda c: Phi(-z(c)), lambda c: Phi(z(c)))
        up, down = (high, low) if outside else (low, high)
        curve = lambda c: _below(l, c).replace(r"\Phi", r"\varphi")
        e = mean + slope * ((bell(z(up)) if up is not None else 0) - (bell(z(down)) if down is not None else 0)) / P
        minus = slope.could_extract_minus_sign()
        if up is None or down is None:
            top, minus = curve(down if up is None else up), minus != (up is None)
        else:
            top = f"{curve(up)}-{curve(down)}"
        size = tex(-slope if slope.could_extract_minus_sign() else slope)
        size = "" if size == "1" else (_wrapped(size) if "+" in size or "-" in size else size) + r" \, "
        return e, lambda P: ("" if mean == 0 else tex(mean) + " ") + ("- " if minus else "" if mean == 0 else "+ ") + rf"{size}\frac{{{top}}}{{{P}}}"
    if kind == "student":
        n, m, s = p
        z = lambda c: (c - m) / s
        up, down = (high, low) if outside else (low, high)
        pdf = lambda t: sp.gamma((n + 1) / 2) / sp.sqrt(n * sp.pi) / sp.gamma(n / 2) * (1 + t ** 2 / n) ** (-(n + 1) / 2)
        weigh = lambda c: 0 if c is None else (n + z(c) ** 2) * pdf(z(c))

        def write(c):
            at = _below(l, c).split(r"\left(", 1)[1][:-len(r"\right)")]
            square = rf"{at}^{{2}}" if at.isalnum() else rf"\left({at}\right)^{{2}}"
            return rf"\left({tex(n)}+{square}\right) \, f_{{{tex(n)}}}\left({at}\right)"

        def line(P):
            sign = "-" if up is None else "" if m == 0 else "+"
            top = write(down if up is None else up) if None in (up, down) else f"{write(up)}-{write(down)}"
            under = "" if n == 2 else _wrapped(tex(n - 1)) + r" \, "
            return ("" if m == 0 else tex(m) + " ") + sign + (" " if m != 0 else "") + ("" if s == 1 else _wrapped(tex(s)) + r" \, ") + rf"\frac{{{top}}}{{{under}{_wrapped(P) if under else P}}}"
        return m + s * (weigh(up) - weigh(down)) / (n - 1) / between(lambda c: StudentCdf(n, -z(c)), lambda c: StudentCdf(n, z(c))), line
    if kind == "beta":
        a, b = p
        moved = ("beta", a + 1, b)
        over, under = lambda a: lambda c: BetaCdf(1 - c, b, a), lambda a: lambda c: BetaCdf(c, a, b)
        mean = a / (a + b)
        return mean * between(over(a + 1), under(a + 1)) / between(over(a), under(a)), lambda P: rf"{tex(mean)} \, \frac{{{_mass(moved, low, high, outside)}}}{{{P}}}"
    if kind == "uniform":
        a, b = p
        if not outside:
            e = ((a if low is None else low) + (b if high is None else high)) / 2
            return e, lambda P: rf"\frac{{{tex(2 * e)}}}{{2}}"
        top = low ** 2 - a ** 2 + b ** 2 - high ** 2
        return top / (2 * (low - a + b - high)), lambda P: rf"\frac{{{tex(top)}}}{{{tex(2 * (b - a))} \, {P}}}" if b - a != HALF else rf"\frac{{{tex(top)}}}{{{P}}}"
    if kind == "gamma" and p[0] == 1:
        m = p[1]
        if high is None:
            return low + m, lambda P: tex(low + m)
        if low is None:
            return m - high / (sp.exp(high / m) - 1), lambda P: rf"{tex(m)} - " + (rf"{tex(high)} \, \frac{{{tex(sp.exp(-high / m))}}}{{{P}}}" if sp.denom(sp.together(high)) != 1 else rf"\frac{{{tex(high * sp.exp(-high / m))}}}{{{P}}}")
        up, down = (high, low) if outside else (low, high)
        weigh = lambda c: c * sp.exp(-c / m)
        return m + (weigh(up) - weigh(down)) / between(lambda c: sp.exp(-c / m)), lambda P: rf"{tex(m)} + \frac{{{tex(weigh(up))}-{_wrapped(tex(weigh(down)))}}}{{{P}}}"
    if kind == "lognormal":
        s = sp.sqrt(p[1])
        over = lambda m: lambda c: Phi((m - sp.log(c)) / s)
        under = lambda m: lambda c: Phi((sp.log(c) - m) / s)
        mean, moved = sp.exp(p[0] + p[1] / 2), ("lognormal", p[0] + p[1], p[1])
        part = _mass(moved, low, high, outside)
        return mean * between(over(moved[1]), under(moved[1])) / between(over(p[0]), under(p[0])), lambda P: rf"{tex(mean)} \, \frac{{{part}}}{{{P}}}"
    # gamma, Weibull, Rayleigh, Nakagami : une fonction gamma incomplète
    if kind == "gamma":
        front, shape, at, above = p[1] / sp.gamma(p[0]), p[0] + 1, lambda c: c / p[1], lambda c: sp.uppergamma(p[0], c / p[1]) / sp.gamma(p[0])
    elif kind == "nakagami":
        front, shape, at = sp.sqrt(p[1] / p[0]) / sp.gamma(p[0]), p[0] + HALF, lambda c: p[0] * c ** 2 / p[1]
        above = lambda c: sp.uppergamma(p[0], at(c)) / sp.gamma(p[0])
    else:
        _need(kind in ("weibull", "rayleigh"))
        k, size = (sp.Integer(2), sp.sqrt(p[0])) if kind == "rayleigh" else p
        front, shape, at = size, 1 + 1 / k, lambda c: (c / size) ** k
        above = lambda c: sp.exp(-at(c))
    big, small = lambda c: sp.uppergamma(shape, at(c)), lambda c: sp.gamma(shape) - sp.uppergamma(shape, at(c))

    def write(order):
        G, g = (lambda c, name=name: rf"{name}\left({tex(order)},\, {tex(at(c))}\right)" for name in (r"\Gamma", r"\gamma"))
        return f"{g(low)}+{G(high)}" if outside else G(low) if high is None else g(high) if low is None else f"{G(low)}-{G(high)}"

    def line(P):
        scale, under = front, P
        if kind in ("gamma", "nakagami") and not P.startswith("P("):          # Γ(k) est aussi dans P : on simplifie
            scale, under = front * sp.gamma(p[0]), write(p[0])
        return ("" if scale == 1 else tex(scale) + r" \, ") + rf"\frac{{{write(shape)}}}{{{under}}}"
    return front * between(big, small) / between(above), line
