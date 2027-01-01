"""Développement d'un calcul, étape par étape, fait par SymPy.

Le moteur (`engine.py`) donne les valeurs ; ici, SymPy refait le calcul à partir des lois de
départ, avec une règle par opération : convolution, changement de variable, répartition du maximum…
Chaque résultat est ensuite comparé à celui du moteur, et refusé s'il n'est pas le même.

Quatre états décrivent une loi : `Const`, `Disc` (valeurs et probabilités exactes), `Gauss`, et
`Dens` (densité donnée par une formule sur chaque intervalle).
"""
from __future__ import annotations

import itertools
import math
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction

import mpmath
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.stats import ncx2
from scipy.special import ndtr

from . import rules
from .engine import ExactSolver, Sampler, _reaches, evaluate
from .laws import Discrete, Samples
from .literal import DB, NormalInv, _name, notes, values_of
from .literal import tex as _tex
from .formulas import num
from .variables import to_sympy
from .writing import latex

X, Y, Z = sp.symbols("x y z", real=True)
MAX_POINTS = 60         # valeurs d'une loi discrète
MAX_CASES = 50_000      # cas énumérés
MAX_ORDER = 12          # tirages, pour un k-ième élément


class NoDerivation(ValueError):
    """Pas de développement connu pour ce bloc."""


class Phi(sp.Function):
    """Répartition de la loi normale centrée réduite."""
    nargs = 1

    def fdiff(self, argindex=1):
        return sp.exp(-self.args[0] ** 2 / 2) / sp.sqrt(2 * sp.pi)

    def _eval_evalf(self, prec):
        a = self.args[0].evalf()
        if not a.is_number:
            return None
        p = float(ndtr(float(a)))
        return sp.Float(p) if p > 1e-290 else sp.Float(mpmath.ncdf(float(a)))          # très loin, un nombre ordinaire vaudrait 0

    def _latex(self, printer, exp=None):
        out = rf"\Phi\left({printer._print(self.args[0])}\right)"
        return out if exp is None else rf"{out}^{{{exp}}}"


class MarcumQ(sp.Function):
    """Q₁(a, b) : probabilité que |a + bruit| dépasse b, avec un bruit de variance 1 par composante."""
    nargs = 2

    def fdiff(self, argindex=1):
        a, b = self.args
        if argindex != 2:
            raise sp.ArgumentIndexError(self, argindex)
        return -b * sp.exp(-(a ** 2 + b ** 2) / 2) * sp.besseli(0, a * b)

    def _eval_evalf(self, prec):
        a, b = (x.evalf() for x in self.args)
        return sp.Float(float(ncx2.sf(float(b) ** 2, 2, float(a) ** 2))) if a.is_number and b.is_number else None

    def _latex(self, printer, exp=None):
        out = rf"Q_1\left({printer._print(self.args[0])},\, {printer._print(self.args[1])}\right)"
        return out if exp is None else rf"{out}^{{{exp}}}"


def _leaves(node):
    """Termes d'une somme de lois."""
    return [x for n in node.inputs for x in _leaves(n)] if node.op == "add" else [node]


@dataclass
class Const:
    value: sp.Expr


@dataclass
class Disc:
    probs: dict             # {valeur: probabilité}, en fractions


@dataclass
class Gauss:
    mean: sp.Expr
    var: sp.Expr


@dataclass
class Dens:
    pieces: list            # [(a, b, f(x))], intervalles disjoints et croissants
    moments: tuple = ()     # (espérance, variance) déjà calculées autrement
    cdf: list = None        # [(a, b, F(x))] si la répartition est déjà connue


@dataclass
class Steps:
    items: list = field(default_factory=list)

    def add(self, title, text="", *lines):
        self.items.append({"title": title, "text": text, "lines": list(lines)})


def tex(e):
    return _tex(e, exact=True)


def show(e):
    return latex(e, {s: _name(s.name) for s in e.free_symbols}, exact=True)


def restore(e, back):
    """Remet les expressions cachées, de la dernière à la première : elles peuvent s'emboîter."""
    for c in reversed(back):
        e = e.xreplace({c: back[c]})
    return e


def tidy(e):
    """Somme de termes simples, un seul exposant par terme : lisible, et sans e^(+x) qui déborderait.

    `simplify` regrouperait les logarithmes en x^x et mettrait les exponentielles en facteur.
    """
    if e.has(sp.log):
        e = sp.expand_log(e, force=True)
    if not e.has(sp.exp, sp.log, sp.Function):
        return sp.factor(e) if not any(p.exp.free_symbols or not p.exp.is_Integer for p in e.atoms(sp.Pow)) else sp.simplify(e)
    fixed, groups = {}, {}

    def hide(q):
        return fixed.setdefault(q, sp.Dummy("c", positive=q.is_positive, real=True))
    e = e.replace(lambda q: q.is_Pow and q.base.is_Add and q.exp.is_Integer and q.exp < 0 and not q.has(sp.exp), hide)
    back = {c: q for q, c in fixed.items()}
    for term in sp.Add.make_args(sp.expand(sp.powsimp(sp.expand(e)), power_exp=False)):
        rate, rest = sp.Integer(0), sp.Integer(1)
        for g in sp.Mul.make_args(term):
            if isinstance(g, sp.exp):
                rate += g.args[0]
            else:
                rest *= g
        rate = sp.expand(restore(rate, back))
        groups[rate] = groups.get(rate, 0) + rest
    out = []
    for rate, rest in groups.items():
        rest = restore(rest, back)
        rest = sp.factor_terms(sp.expand(rest)) if rest.has(sp.log) else sp.factor(rest)
        if rest != 0:
            out.append(rest * sp.exp(sp.factor_terms(rate)))
    return sp.Add(*out)


def gauss_density(g, x=X):
    return sp.exp(-(x - g.mean) ** 2 / (2 * g.var)) / sp.sqrt(2 * sp.pi * g.var)


class Derivation:
    def __init__(self, node):
        self.node, self.values, self.memo = node, values_of(node) if node is not None else {}, {}
        self.conditions = {}        # signes dont dépend le résultat, pour les règles apprises

    # --- outils -------------------------------------------------------------
    def value(self, e):
        """Valeur numérique, avec les valeurs actuelles des variables."""
        return float(sp.N(sp.sympify(e).subs(self.values)))

    def note(self, e):
        e = sp.factor(e)
        if e.free_symbols and e.is_finite is not False and not e.is_positive and not (-e).is_positive:
            v = self.value(e)
            self.conditions[str(e)] = 0 if abs(v) < 1e-12 else 1 if v > 0 else -1

    def _branch(self, e):
        """Garde, dans un résultat par cas, celui des valeurs actuelles."""
        def pick(*cases):
            for value, cond in cases:
                if isinstance(cond, sp.core.relational.Relational):
                    self.note(cond.lhs - cond.rhs)
                if sp.sympify(cond).subs(self.values) == True:      # noqa: E712 (booléen sympy)
                    return value
            raise NoDerivation("Cas indéterminé.")
        return e.replace(sp.Piecewise, pick)

    def integrate(self, f, x, a, b):
        """Intégrale exacte de f sur [a, b], réservée aux formes que SymPy traite vite et sûrement."""
        whole = b == sp.oo and a == 0
        t = sp.Dummy("t", positive=True) if self.value(a) >= 0 else sp.Dummy("t", real=True)
        total, fixed = sp.Integer(0), {}

        def hide(e):        # un dénominateur comme A − σ, que expand répartirait partout
            return fixed.setdefault(e, sp.Dummy("c", positive=True) if e.is_positive else sp.Dummy("c", real=True))
        f = f.subs(x, t).replace(lambda e: e.is_Pow and e.base.is_Add and not e.has(t), hide)
        back = {c: e for e, c in fixed.items()}
        for term in sp.Add.make_args(sp.expand(sp.powsimp(sp.expand(f)), power_exp=False)):
            if not self._easy(term, t, whole):
                raise NoDerivation("Intégrale sans forme simple.")
            total += self._branch(sp.integrate(restore(term, back), (t, a, b), conds="none"))
        if total.has(sp.Integral, sp.zoo, sp.nan, sp.oo):
            raise NoDerivation("Intégrale sans forme simple.")
        return tidy(total)

    @staticmethod
    def _easy(term, t, whole):
        """c · t^p · e^(αt) · ln(t)^j, avec p entier dès qu'une borne coupe l'exponentielle."""
        rate, power, logs = False, sp.Integer(0), 0
        for g in sp.Mul.make_args(term):
            base, p = g.as_base_exp()
            if not g.has(t):
                continue
            if isinstance(g, sp.exp) or not base.has(t):
                if not sp.expand(p).is_polynomial(t) or sp.degree(sp.expand(p), t) > 1:
                    return False
                rate = True
            elif base == t and not p.has(t):
                power += p
            elif base == sp.log(t) and p.is_Integer and 0 < p <= 2:
                logs = int(p)
            else:
                return False
        if rate and logs:
            return whole and logs == 1
        return not rate or whole or bool(power.is_Integer and power >= 0)

    def refine(self, pieces):
        """Additionne des morceaux qui peuvent se recouvrir."""
        cuts = self._sorted([c for a, b, _ in pieces for c in (a, b)])
        out = []
        for a, b in zip(cuts, cuts[1:]):
            va, vb = self.value(a), self.value(b)
            f = sum((g for c, d, g in pieces if self.value(c) <= va and vb <= self.value(d)), sp.Integer(0))
            if f != 0:
                out.append((a, b, f))
        return out

    def _sorted(self, cuts):
        """Bornes croissantes, sans doublon numérique."""
        out = []
        for c in sorted((c for c in cuts if c is not sp.nan), key=self.value):      # nan : ∞ − ∞
            if not out or not math.isclose(self.value(c), self.value(out[-1]), rel_tol=1e-12, abs_tol=1e-12):
                out.append(c)
        for a, b in itertools.combinations([c for c in cuts if c is not sp.nan and c not in (sp.oo, -sp.oo)], 2):
            self.note(b - a)
        return out

    def cdf(self, law, x=X):
        """[(a, b, F(x))] sur toute la droite."""
        if isinstance(law, Gauss):
            return [(-sp.oo, sp.oo, Phi((x - law.mean) / sp.sqrt(law.var)))]
        if law.cdf:
            return [(a, b, F.subs(X, x)) for a, b, F in law.cdf]
        out, below = [], sp.Integer(0)
        if law.pieces[0][0] != -sp.oo:
            out.append((-sp.oo, law.pieces[0][0], below))
        for i, (a, b, f) in enumerate(law.pieces):
            if i and self.value(a) > self.value(law.pieces[i - 1][1]):
                out.append((law.pieces[i - 1][1], a, below))
            u = sp.Dummy("u", real=True)
            top = sp.Symbol("x_haut", positive=True) if self.value(a) >= 0 else x
            out.append((a, b, tidy(below + self.integrate(f.subs(X, u), u, a, top)).subs(top, x)))
            below = tidy(below + self.integrate(f, X, a, b))
        if law.pieces[-1][1] != sp.oo:
            out.append((law.pieces[-1][1], sp.oo, sp.Integer(1)))
        return out

    def about(self, e):
        """« ≈ 0,3333 », sauf si c'est déjà ce qui est écrit."""
        v = num(self.value(e))
        return "" if v == show(e) else (" = " if e.is_Rational and sp.Rational(v.replace("{,}", ".").replace(" ", "") if "10" not in v else "0") == e else r" \approx ") + v

    def interval(self, x, a, b):
        if b == sp.oo:
            return "" if a == -sp.oo else rf",\; {x} \ge {tex(a)}"
        return rf",\; {x} \le {tex(b)}" if a == -sp.oo else rf",\; {tex(a)} \le {x} \le {tex(b)}"

    def density_lines(self, law, name, x):
        s = sp.Symbol(x, real=True)
        if isinstance(law, Gauss):
            return [rf"{name} \sim \mathcal{{N}}\left({tex(law.mean)},\, {tex(law.var)}\right)"]
        if isinstance(law, Const):
            return [f"{name} = {tex(law.value)}"]
        if isinstance(law, Disc):
            return [rf"P({name} = {tex(v)}) = {show(p)}" for v, p in list(law.probs.items())[:8]] + \
                ([rf"\ldots \; {len(law.probs)} \text{{ valeurs}}"] if len(law.probs) > 8 else [])
        return [rf"f_{{{name}}}({x}) = {show(f.subs(X, s))}{self.interval(x, a, b)}" for a, b, f in law.pieces]

    # --- lois ---------------------------------------------------------------
    def law(self, node, steps=None):
        """Loi de `node` ; ses étapes propres sont ajoutées à `steps`."""
        if steps is None and node in self.memo:
            return self.memo[node]
        if node.dim or node.is_complex:
            raise NoDerivation("Le développement porte sur un nombre réel : prends un élément, un module ou un résumé.")
        steps = Steps() if steps is None else steps
        rule = getattr(self, "_" + node.op, None)
        if not rule:
            raise NoDerivation("Pas encore de développement pour ce type de bloc.")
        out = rule(node, steps)
        self.memo[node] = out
        return out

    def _independent(self, nodes):
        seen = set()
        for n in nodes:
            sources = _reaches(n, ())[0]
            if seen & sources:
                raise NoDerivation("Deux entrées partagent le même tirage : ce cas n'a pas encore de développement.")
            seen |= sources

    def _inputs(self, node, steps):
        self._independent(node.inputs)
        laws = [self.law(n) for n in node.inputs]
        names = ["X", "Y"] if len(laws) == 2 else ["X"] if len(laws) == 1 else [f"X_{{{i + 1}}}" for i in range(len(laws))]
        lines = [line for law, n in zip(laws, names) for line in self.density_lines(law, n, "y" if n == "Y" else "x")]
        steps.add("Lois de départ", "Les entrées sont indépendantes." if len(laws) > 1 else "", *lines)
        return laws

    def _source(self, node, steps):
        law = node.params["law"]
        if node.literal:
            kind, *p = node.literal[0], *map(to_sympy, node.literal[1])
            if kind == "const":
                return Const(p[0])
            if kind == "normal":
                out = Gauss(*p)
                steps.add("Densité", "", self.density_lines(out, "X", "x")[0], f"f_X(x) = {show(gauss_density(out))}")
                return out
            if kind == "uniform":
                out = Dens([(p[0], p[1], 1 / (p[1] - p[0]))])
            elif kind == "gamma":
                k, t = p
                out = Dens([(sp.Integer(0), sp.oo, X ** (k - 1) * sp.exp(-X / t) / (sp.gamma(k) * t ** k))])
            elif kind == "rayleigh":
                out = Dens([(sp.Integer(0), sp.oo, 2 * X / p[0] * sp.exp(-X ** 2 / p[0]))])
            elif kind == "weibull":
                k, t = p
                out = Dens([(sp.Integer(0), sp.oo, k / t * (X / t) ** (k - 1) * sp.exp(-(X / t) ** k))])
            elif kind == "nakagami":
                k, w = p
                out = Dens([(sp.Integer(0), sp.oo, 2 * (k / w) ** k / sp.gamma(k) * X ** (2 * k - 1) * sp.exp(-k * X ** 2 / w))])
            else:
                raise NoDerivation("Pas encore de développement pour cette loi.")
            steps.add("Densité", "", *self.density_lines(out, "X", "x"))
            return out
        if isinstance(law, Discrete) and len(law.values) <= MAX_POINTS:
            out = Disc({sp.Rational(f"{v:.12g}"): _fraction(p) for v, p in zip(law.values, law.probs)})
            if sum(out.probs.values()) == 1:
                steps.add("Probabilités", "", *self.density_lines(out, "X", "x"))
                return out
        raise NoDerivation("Pas encore de développement pour cette loi.")

    def _affine(self, law, k, c):
        """k X + c."""
        if k == 0:
            return Const(c)
        if isinstance(law, Const):
            return Const(k * law.value + c)
        if isinstance(law, Disc):
            return Disc({k * v + c: p for v, p in law.probs.items()})
        if isinstance(law, Gauss):
            return Gauss(k * law.mean + c, k ** 2 * law.var)
        up = self.value(k) > 0
        size = k if up else -k
        out = [(k * (a if up else b) + c, k * (b if up else a) + c, sp.powsimp(f.subs(X, (X - c) / k) / size))
               for a, b, f in law.pieces]
        return Dens(out if up else out[::-1])

    def _shift(self, law, k, c, steps, rule):
        out = self._affine(law, k, c)
        if isinstance(out, Dens):
            steps.add("Changement de variable affine", "Multiplier par k étale la densité et divise sa hauteur par |k|.",
                      rule, r"f_Z(z) = \frac{1}{|k|} f_X\left(\frac{z-c}{k}\right)", *self.density_lines(out, "Z", "z"))
        else:
            steps.add("Transformation affine", "", rule, *self.density_lines(out, "Z", "z"))
        return out

    def _add(self, node, steps):
        laws = self._inputs(node, steps)
        return self._fold(laws, steps, self._sum)

    def _sub(self, node, steps):
        a, b = self._inputs(node, steps)
        if not isinstance(b, Const):
            b = self._affine(b, sp.Integer(-1), sp.Integer(0))
            steps.add("Opposé de Y", "X − Y est la somme de X et de −Y.", *self.density_lines(b, "-Y", "y"))
            return self._sum(a, b, steps)
        return self._shift(a, sp.Integer(1), -b.value, steps, rf"Z = X - {_group(b.value)}")

    def _fold(self, laws, steps, f):
        out = laws[0]
        for i, law in enumerate(laws[1:]):
            if len(laws) > 2:
                steps.add(f"Entrée {i + 2}", "X est le résultat précédent, Y l'entrée suivante.")
            out = f(out, law, steps)
        return out

    def _sum(self, a, b, steps):
        if isinstance(a, Const):
            a, b = b, a
        if isinstance(b, Const):
            return self._shift(a, sp.Integer(1), b.value, steps, rf"Z = X + {_group(b.value)}")
        if isinstance(a, Disc) and isinstance(b, Disc):
            return self._enumerate([a, b], lambda v: v[0] + v[1], steps, "P(Z = z) = \\sum_{x} P(X = x) P(Y = z-x)")
        if isinstance(a, Gauss) and isinstance(b, Gauss):
            t = sp.Symbol("t", real=True)
            out = Gauss(sp.simplify(a.mean + b.mean), sp.simplify(a.var + b.var))
            ma, mb, mz = (g.mean * t + g.var * t ** 2 / 2 for g in (a, b, out))
            assert sp.expand(ma + mb - mz) == 0
            steps.add("Fonctions génératrices", "Pour des variables indépendantes, elles se multiplient.",
                      r"M_X(t) = E[e^{tX}] = " + _exp(ma), "M_Y(t) = " + _exp(mb),
                      r"M_Z(t) = M_X(t) M_Y(t) = " + _exp(sp.collect(sp.expand(mz), t)))
            steps.add("Loi reconnue", "C'est la fonction génératrice d'une loi normale.", *self.density_lines(out, "Z", "z"))
            return out
        if isinstance(a, Disc) or isinstance(b, Disc):
            return self._mixed_sum(*((a, b) if isinstance(a, Disc) else (b, a)), steps)
        if isinstance(a, Gauss) or isinstance(b, Gauss):
            raise NoDerivation("Somme d'une normale et d'une autre loi continue : pas de forme simple.")
        return self._convolve(a, b, steps, product=False)

    def _mixed_sum(self, d, c, steps):
        if isinstance(c, Gauss):
            raise NoDerivation("Mélange de lois normales : pas encore de développement.")
        shifted = [(self._affine(c, sp.Integer(1), v), p) for v, p in d.probs.items()]
        out = Dens(self.refine([(a, b, p * f) for law, p in shifted for a, b, f in law.pieces]))
        steps.add("Formule des probabilités totales", "On fixe la valeur v de l'entrée discrète D, puis on additionne.",
                  r"f_Z(z) = \sum_{v} P(D = v) f_C(z-v)", *self.density_lines(out, "Z", "z"))
        return out

    def _convolve(self, a, b, steps, product):
        """Densité de X + Y ou de X Y, un intervalle de z à la fois."""
        found, lines = [], []
        for (a0, a1, f), (b0, b1, g) in itertools.product(a.pieces, b.pieces):
            if product and min(self.value(a0), self.value(b0)) < 0:
                raise NoDerivation("Produit développé seulement pour des lois positives.")
            pair = (lambda p, q: p * q if p != 0 and q != 0 else sp.Integer(0)) if product else (lambda p, q: p + q)
            cuts = self._sorted([pair(p, q) for p in (a0, a1) for q in (b0, b1)])
            low = (lambda z: z / b1 if b1 != sp.oo else sp.Integer(0)) if product else (lambda z: z - b1)
            high = (lambda z: z / b0 if b0 != 0 else sp.oo) if product else (lambda z: z - b0)
            z = sp.Symbol("z", positive=True) if self.value(cuts[0]) >= 0 else Z
            inside = f * (g.subs(X, z / X) / X if product else g.subs(X, z - X))
            for z0, z1 in zip(cuts, cuts[1:]):
                mid = _between(self.value(z0), self.value(z1))
                at = {z: mid}
                lo = max((a0, low(z)), key=lambda e: self.value(e.subs(at)))
                hi = min((a1, high(z)), key=lambda e: self.value(e.subs(at)))
                h = self._integrate_at(inside, X, lo, hi, z, mid)
                found.append((z0, z1, h.subs(z, X)))
                lines.append(rf"\int_{{{show(lo)}}}^{{{show(hi)}}} {_group(tidy(inside))} \, dx = {show(h)}{self.interval('z', z0, z1)}")
        out = Dens([(p, q, tidy(f)) for p, q, f in self.refine(found)])
        rule = r"f_Z(z) = \int f_X(x) f_Y\left(\frac{z}{x}\right) \frac{1}{x} \, dx" if product else r"f_Z(z) = \int f_X(x) f_Y(z-x) \, dx"
        steps.add("Densité du produit" if product else "Produit de convolution",
                  "x et z/x doivent rester dans leurs intervalles : les bornes dépendent de z." if product
                  else "x et z − x doivent rester dans leurs intervalles : les bornes dépendent de z.", rule)
        steps.add("Calcul des intégrales", "Une intégrale par intervalle de z.", *lines[:12],
                  *([r"\ldots"] if len(lines) > 12 else []))
        steps.add("Densité obtenue", "", *self.density_lines(out, "Z", "z"))
        return out

    def _integrate_at(self, f, x, lo, hi, z, mid):
        """Intégrale dont les bornes dépendent de z, connu numériquement près de `mid`."""
        self.values[z] = mid
        try:
            return self.integrate(f, x, lo, hi)
        finally:
            del self.values[z]

    def _mul(self, node, steps):
        return self._fold(self._inputs(node, steps), steps, self._product)

    def _product(self, a, b, steps):
        if isinstance(a, Const):
            a, b = b, a
        if isinstance(b, Const):
            return self._shift(a, b.value, sp.Integer(0), steps, rf"Z = {_group(b.value)} X")
        if isinstance(a, Disc) and isinstance(b, Disc):
            return self._enumerate([a, b], lambda v: v[0] * v[1], steps, r"P(Z = z) = \sum_{x y = z} P(X = x) P(Y = y)")
        if isinstance(a, Dens) and isinstance(b, Dens):
            return self._convolve(a, b, steps, product=True)
        raise NoDerivation("Produit sans forme simple.")

    def _div(self, node, steps):
        a, b = self._inputs(node, steps)
        if not isinstance(b, Const):
            raise NoDerivation("Quotient développé seulement pour un diviseur constant.")
        return self._shift(a, 1 / b.value, sp.Integer(0), steps, rf"Z = \frac{{X}}{{{tex(b.value)}}}")

    def _enumerate(self, laws, f, steps, rule):
        if math.prod(len(d.probs) for d in laws) > MAX_CASES:
            raise NoDerivation("Trop de cas à énumérer.")
        out = {}
        for case in itertools.product(*(d.probs.items() for d in laws)):
            v = f([v for v, _ in case])
            out[v] = out.get(v, 0) + math.prod((Fraction(int(p.p), int(p.q)) for _, p in case), start=Fraction(1))
        out = Disc({v: sp.Rational(p.numerator, p.denominator) for v, p in sorted(out.items())})
        steps.add("Énumération des cas", "On additionne les probabilités des cas qui donnent la même valeur.",
                  rule, *self.density_lines(out, "Z", "z"))
        return out

    # --- fonctions ----------------------------------------------------------
    def _apply(self, node, steps):
        f, source = node.params["f"], node.inputs[0]
        if source.is_complex:
            return self._modulus(source, f, steps)
        law, = self._inputs(node, steps)
        f = {"abs2": "square", "real": "id"}.get(f, f)
        u = sp.Dummy("u", positive=True)
        # fonction g, puis réciproque sur chaque côté de 0
        table = {"id": (lambda x: x, lambda z: z), "square": (lambda x: x ** 2, sp.sqrt), "abs": (lambda x: x, lambda z: z),
                 "sqrt": (sp.sqrt, lambda z: z ** 2), "exp": (sp.exp, sp.log), "log": (sp.log, sp.exp),
                 "db": (lambda x: DB * sp.log(x), lambda z: 10 ** (z / 10)),
                 "db20": (lambda x: 2 * DB * sp.log(x), lambda z: 10 ** (z / 20))}
        if f not in table:
            raise NoDerivation("Pas de développement pour cette fonction.")
        g, back = table[f]
        even = f in ("square", "abs", "db20")
        if isinstance(law, Const):
            return Const(g(sp.Abs(law.value) if even else law.value))
        if isinstance(law, Disc):
            return self._enumerate([law], lambda v: g(sp.Abs(v[0]) if even else v[0]), steps,
                                   r"P(Z = z) = \sum_{g(x) = z} P(X = x)")
        gauss = law if isinstance(law, Gauss) else None
        pieces = [(-sp.oo, sp.oo, gauss_density(law))] if gauss else law.pieces
        if even:
            pieces = [q for a, b, h in pieces for q in self._split(a, b, h)]
        elif f in ("sqrt", "log", "db") and self.value(pieces[0][0]) < 0:
            raise NoDerivation("Cette fonction demande des valeurs positives.")
        found, square, first = [], sp.Integer(0), sp.Integer(0)
        for a, b, h in pieces:
            left = even and self.value(b) <= 0
            if left:
                a, b, h = -b, -a, h.subs(X, -X)
            ends = [sp.limit(g(u), u, c, "+" if c == 0 else "-") if c in (0, sp.oo) else g(c) if c != -sp.oo else
                    (sp.Integer(0) if f == "exp" else c) for c in (a, b)]
            z = sp.Symbol("z", positive=True) if self.value(ends[0]) >= 0 else Z
            found.append((*ends, (h.subs(X, back(z)) * sp.diff(back(z), z)).subs(z, X)))
            if not gauss:
                first += self._mean_or_none(g(X) * h, a, b)
                square += self._mean_or_none(g(X) ** 2 * h, a, b)
        out = Dens([(a, b, h if f in ("db", "db20") else tidy(h)) for a, b, h in self.refine(found)])
        rule = r"f_Z(z) = \sum_{x \,:\, g(x) = z} \frac{f_X(x)}{|g'(x)|}" if even else r"f_Z(z) = \frac{f_X(x)}{|g'(x)|},\; x = g^{-1}(z)"
        name = {"db": r"10 \log_{10} x", "db20": r"20 \log_{10} |x|", "abs": "|x|"}.get(f) or show(g(X))
        steps.add("Changement de variable", "Deux valeurs opposées de x donnent le même z." if even else "La fonction est croissante.",
                  f"z = g(x) = {name}", rule, *self.density_lines(out, "Z", "z"))
        if gauss and f in ("square", "exp"):
            m, v = gauss.mean, gauss.var        # moments connus d'une gaussienne
            first, square = (m ** 2 + v, m ** 4 + 6 * m ** 2 * v + 3 * v ** 2) if f == "square" else (sp.exp(m + v / 2), sp.exp(2 * m + 2 * v))
        if not first.has(sp.nan) and not square.has(sp.nan) and first != 0:
            out.moments = sp.simplify(first), sp.simplify(square - first ** 2)
            steps.add("Théorème de transfert", "L'espérance s'obtient sans passer par la densité de Z.",
                      rf"E[Z] = \int g(x) f_X(x) \, dx = {tex(first)}")
        return out

    def _mean_or_none(self, f, a, b):
        try:
            return self.integrate(f, X, a, b)
        except NoDerivation:
            return sp.nan

    def _split(self, a, b, h):
        if self.value(a) < 0 < self.value(b):
            return [(a, sp.Integer(0), h), (sp.Integer(0), b, h)]
        return [(a, b, h)]

    def _modulus(self, source, f, steps):
        """|Z|² et |Z| pour un module constant ou une moyenne, plus du bruit gaussien complexe centré."""
        parts = _leaves(source)
        if f not in ("abs", "abs2") or any(not n.literal or n.literal[0] not in ("cn", "circle") for n in parts):
            raise NoDerivation("Développement disponible seulement pour du bruit gaussien complexe, avec ou sans signal de module constant.")
        if len(set(parts)) < len(parts):
            raise NoDerivation("Deux entrées partagent le même tirage : ce cas n'a pas encore de développement.")
        noise = [tuple(map(to_sympy, n.literal[1])) for n in parts if n.literal[0] == "cn"]
        circles = [to_sympy(n.literal[1][0]) for n in parts if n.literal[0] == "circle"]
        mu, v = sum((m for m, _ in noise), sp.Integer(0)), sum((w for _, w in noise), sp.Integer(0))
        if len(circles) > 1 or circles and mu != 0 or not noise:
            raise NoDerivation("Développement disponible avec un seul signal de module constant, plus du bruit.")
        level = circles[0] if circles else sp.Abs(mu)
        if level != 0:
            return self._rice(level, v, f, steps, bool(circles))
        r, x = sp.symbols("r x", positive=True)
        start = sp.sqrt(x) if f == "abs2" else x
        joint = sp.exp(-r ** 2 / v) / (sp.pi * v)
        tail = sp.simplify(sp.integrate(2 * sp.pi * r * joint, (r, start, sp.oo), conds="none"))
        out = Dens([(sp.Integer(0), sp.oo, sp.simplify(-sp.diff(tail, x)).subs(x, X))])
        steps.add("Loi de départ", "W est complexe ; sa densité ne dépend que de son module r.",
                  rf"W \sim \mathcal{{CN}}\left(0,\, {tex(v)}\right)", f"f(w) = {show(joint)},\\; r = |w|")
        steps.add("Passage en coordonnées polaires", "L'angle fait un tour complet, d'où le facteur 2π.",
                  rf"P(Z > z) = \int_{{{show(start).replace('x', 'z')}}}^{{\infty}} {show(joint)} \, 2 \pi r \, dr = {show(tail.subs(x, sp.Symbol('z', positive=True)))}")
        steps.add("Densité", "On dérive la répartition.", r"f_Z(z) = -\frac{d}{dz} P(Z > z)", *self.density_lines(out, "Z", "z"))
        return out

    def _rice(self, a, v, f, steps, circle):
        """|a + bruit| : l'intégrale sur l'angle donne une fonction de Bessel, celle sur le module un Q de Marcum."""
        m, var = tex(a), tex(v)
        w = r"W = S + N,\; |S| = " + m if circle else rf"W = \mu + N,\; |\mu| = {m}"
        steps.add("Loi de départ", "Le bruit N a la même loi dans toutes les directions : la phase du signal ne change rien, on la prend nulle."
                  if circle else "Seul le module de la moyenne compte : le bruit N a la même loi dans toutes les directions.",
                  w + rf",\; N \sim \mathcal{{CN}}\left(0,\, {var}\right)",
                  "f(w) = " + show(1 / (sp.pi * v)) + rf" \, e^{{-\frac{{|w-{_group(a)}|^{{2}}}}{{{var}}}}}")
        r, x = sp.symbols("r x", positive=True)
        ring = 2 * r / v * sp.exp(-(r ** 2 + a ** 2) / v) * sp.besseli(0, 2 * a * r / v)
        steps.add("Passage en coordonnées polaires", "On écrit w avec son module r et son angle θ, puis on additionne sur tous les angles.",
                  rf"|w-{_group(a)}|^{{2}} = r^{{2}} + {show(a ** 2)} - {show(2 * a * r)} \cos \theta",
                  rf"f_R(r) = \int_{{0}}^{{2 \pi}} {show(r / (sp.pi * v))} \, e^{{-\frac{{r^{{2}} + {show(a ** 2)} - {show(2 * a * r)} \cos \theta}}{{{var}}}}} \, d\theta")
        steps.add("Intégrale sur l'angle", "I₀ est la fonction de Bessel modifiée : elle n'a pas de forme plus simple.",
                  r"I_0(x) = \frac{1}{2 \pi} \int_{0}^{2 \pi} e^{x \cos \theta} \, d\theta", f"f_R(r) = {show(ring)}")
        first, second = MarcumQ(sp.sqrt(2 / v) * a, sp.sqrt(2 * X / v) if f == "abs2" else sp.sqrt(2 / v) * X), None
        density = sp.exp(-(X + a ** 2) / v) * sp.besseli(0, 2 * a * sp.sqrt(X) / v) / v if f == "abs2" else ring.subs(r, X)
        if f == "abs2":
            second = (sp.expand(a ** 2 + v), sp.expand(v ** 2 + 2 * a ** 2 * v))
        out = Dens([(sp.Integer(0), sp.oo, density)], moments=second or (), cdf=[(sp.Integer(0), sp.oo, 1 - first)])
        if f == "abs2":
            steps.add("Changement de variable", "Z est le carré du module.", r"z = r^{2},\; f_Z(z) = \frac{f_R(\sqrt{z})}{2 \sqrt{z}}", *self.density_lines(out, "Z", "z"))
        else:
            steps.add("Densité obtenue", "C'est la loi de Rice.", *self.density_lines(out, "Z", "z"))
        steps.add("Répartition", "Cette intégrale porte un nom : Q₁, la fonction de Marcum.",
                  r"Q_1(a, b) = \int_{b}^{\infty} t \, e^{-\frac{t^{2} + a^{2}}{2}} I_0(a t) \, dt",
                  f"P(Z > z) = {show(first.subs(X, sp.Symbol('z', positive=True)))}")
        return out

    # --- ordre et répétitions -----------------------------------------------
    def _kth(self, node, steps):
        laws, k = self._inputs(node, steps), node.params["k"]
        n = len(laws)
        if all(isinstance(d, Disc) for d in laws):
            return self._enumerate(laws, lambda v: sorted(v)[-k], steps, r"P(Z = z) = \sum_{\text{cas où } Z = z} \prod_i P(X_i = x_i)")
        if k not in (1, n) or not all(isinstance(d, (Dens, Gauss)) for d in laws):
            raise NoDerivation("Développement disponible pour le maximum et le minimum de lois continues.")
        cdfs = [self.cdf(d) for d in laws]
        cuts = self._sorted([c for F in cdfs for a, b, _ in F for c in (a, b)])
        pieces = []
        for a, b in zip(cuts, cuts[1:]):
            mid = _between(self.value(a), self.value(b))
            parts = [next(g for p, q, g in F if self.value(p) <= mid <= self.value(q)) for F in cdfs]
            pieces.append((a, b, sp.prod(parts) if k == 1 else 1 - sp.prod([1 - g for g in parts])))
        rule = r"F_Z(z) = P(\text{tous} \le z) = \prod_i F_i(z)" if k == 1 else r"F_Z(z) = 1-P(\text{tous} > z) = 1-\prod_i \left(1-F_i(z)\right)"
        return self._from_cdf(pieces, steps, "Répartition du maximum" if k == 1 else "Répartition du minimum", rule)

    def _from_cdf(self, pieces, steps, title, rule, text="Les tirages sont indépendants : les probabilités se multiplient."):
        kept = [(a, b, F) for a, b, F in pieces if F.has(X)]
        steps.add(title, text, rule, *[f"F_Z(z) = {show(F.subs(X, Z))}{self.interval('z', a, b)}" for a, b, F in kept])
        out = Dens([(a, b, sp.diff(F, X) if F.has(Phi) or F.is_Pow or (1 - F).is_Pow else tidy(sp.diff(F, X)))
                    for a, b, F in kept], cdf=pieces)
        steps.add("Densité", "On dérive la répartition.", r"f_Z(z) = F_Z'(z)", *self.density_lines(out, "Z", "z"))
        return out

    def _repeat(self, node, steps):
        law, = self._inputs(node, steps)
        n, agg, k = node.params["n"], node.params["agg"], node.params["k"]
        size = to_sympy(node.literal[1][0]) if node.literal else sp.Integer(n)
        if isinstance(law, Const):
            raise NoDerivation("L'entrée est constante.")
        if isinstance(law, Disc):
            pick = {"sum": sum, "mean": lambda v: sum(v) / sp.Integer(n), "kth_largest": lambda v: sorted(v)[-k],
                    "kth_smallest": lambda v: sorted(v)[k - 1], "sum_top": lambda v: sum(sorted(v)[-k:]),
                    "sum_bottom": lambda v: sum(sorted(v)[:k])}[agg]
            return self._enumerate([law] * n, pick, steps, r"P(Z = z) = \sum_{\text{cas où } Z = z} \prod_i P(X_i = x_i)")
        if agg in ("sum", "mean"):
            out = self._repeat_sum(law, n, size, steps)
            return out if agg == "sum" else self._shift(out, 1 / size, sp.Integer(0), steps, rf"\text{{moyenne}} = \frac{{1}}{{{tex(size)}}} \times \text{{somme}}")
        if agg not in ("kth_largest", "kth_smallest"):
            raise NoDerivation("Pas encore de développement pour cette façon de résumer.")
        j = k if agg == "kth_largest" else n - k + 1
        if n > MAX_ORDER and j not in (1, n):
            raise NoDerivation(f"Développement limité à {MAX_ORDER} tirages pour un k-ième élément.")
        N = size if j in (1, n) else sp.Integer(n)
        pieces = []
        for a, b, F in self.cdf(law):
            G = F ** N if j == 1 else 1 - (1 - F) ** N if j == n else \
                sum(sp.binomial(n, i) * (1 - F) ** i * F ** (n - i) for i in range(j))
            pieces.append((a, b, G))
        rule = {1: rf"F_Z(z) = F_X(z)^{{{tex(N)}}}", n: rf"F_Z(z) = 1-\left(1-F_X(z)\right)^{{{tex(N)}}}"}.get(
            j, rf"F_Z(z) = \sum_{{i=0}}^{{{j - 1}}} \binom{{{n}}}{{i}} \left(1-F_X(z)\right)^{{i}} F_X(z)^{{{n}-i}}")
        return self._from_cdf(pieces, steps, "Répartition du k-ième élément" if 1 < j < n else
                              "Répartition du maximum" if j == 1 else "Répartition du minimum", rule,
                              "Au plus k − 1 tirages dépassent z." if 1 < j < n else
                              "Les tirages sont indépendants : les probabilités se multiplient.")

    def _repeat_sum(self, law, n, size, steps):
        t = sp.Symbol("t", real=True)
        if isinstance(law, Gauss):
            out = Gauss(sp.simplify(size * law.mean), sp.simplify(size * law.var))
            steps.add("Fonction génératrice", "Pour des tirages indépendants, elle est élevée à la puissance n.",
                      "M_X(t) = " + _exp(law.mean * t + law.var * t ** 2 / 2),
                      rf"M_Z(t) = M_X(t)^{{{tex(size)}}} = " + _exp(out.mean * t + out.var * t ** 2 / 2))
            steps.add("Loi reconnue", "C'est la fonction génératrice d'une loi normale.", *self.density_lines(out, "Z", "z"))
            return out
        shape = self._as_gamma(law)
        if shape:
            k, scale = shape
            out = Dens([(sp.Integer(0), sp.oo, X ** (size * k - 1) * sp.exp(-X / scale) / (sp.gamma(size * k) * scale ** (size * k)))])
            steps.add("Fonction génératrice", "Pour des tirages indépendants, elle est élevée à la puissance n.",
                      rf"M_X(t) = \left(1-{tex(scale)} t\right)^{{-{_group(k)}}}",
                      rf"M_Z(t) = M_X(t)^{{{tex(size)}}} = \left(1-{tex(scale)} t\right)^{{-{_group(sp.simplify(size * k))}}}")
            steps.add("Loi reconnue", "C'est la fonction génératrice d'une loi gamma.",
                      rf"Z \sim \text{{Gamma}}\left({tex(size * k)},\, {tex(scale)}\right)", *self.density_lines(out, "Z", "z"))
            return out
        if n > 4:
            raise NoDerivation("Somme développée jusqu'à 4 tirages pour cette loi.")
        return self._fold([law] * n, steps, self._sum) if n > 1 else law

    def _as_gamma(self, law):
        """(forme, échelle) si la densité est celle d'une loi gamma."""
        if len(law.pieces) != 1 or law.pieces[0][:2] != (0, sp.oo):
            return None
        x = sp.Symbol("x", positive=True)
        slope = sp.simplify(x * sp.diff(sp.log(law.pieces[0][2].subs(X, x)), x))        # (k − 1) − x/θ
        a, b = sp.simplify(slope.subs(x, 0)), sp.simplify(sp.diff(slope, x))
        return None if b.has(x) or b == 0 or a.has(x) else (sp.simplify(a + 1), sp.simplify(-1 / b))

    # --- décisions ----------------------------------------------------------
    def _gt(self, node, steps):
        a, b = self._inputs(node, steps)
        return self._bernoulli(self._above(a, b, steps, strict=node.op == "gt"))

    _ge = _gt

    @staticmethod
    def _bernoulli(p):
        return Disc({sp.Integer(0): sp.simplify(1 - p), sp.Integer(1): p})

    def _above(self, a, b, steps, strict=True):
        """P(X > Y)."""
        if isinstance(a, Gauss) and isinstance(b, (Gauss, Const)):
            mean, var = (a.mean - b.mean, a.var + b.var) if isinstance(b, Gauss) else (a.mean - b.value, a.var)
            p = Phi(sp.simplify(mean / sp.sqrt(var)))
            steps.add("Loi de la différence", "X − Y est encore gaussienne.",
                      rf"X-Y \sim \mathcal{{N}}\left({tex(mean)},\, {tex(var)}\right)", rf"P(X > Y) = P(X-Y > 0) = {show(p)}")
            return p
        if isinstance(a, Const) and isinstance(b, Gauss):
            p = Phi(sp.simplify((a.value - b.mean) / sp.sqrt(b.var)))
            steps.add("Répartition", "", f"P(Y < X) = {show(p)}")
            return p
        if isinstance(a, Const) and isinstance(b, Const):
            raise NoDerivation("Les deux entrées sont constantes.")
        if isinstance(b, Const):
            a = Disc(a.probs) if isinstance(a, Disc) else a
            b = Disc({b.value: sp.Integer(1)})
        if isinstance(a, Const):
            a = Disc({a.value: sp.Integer(1)})
        if isinstance(a, Disc) and isinstance(b, Disc):
            keep = (lambda v, w: self.value(v - w) > 1e-12) if strict else (lambda v, w: self.value(v - w) > -1e-12)
            p = sum((p * q for v, p in a.probs.items() for w, q in b.probs.items() if keep(v, w)), sp.Integer(0))
            sign = ">" if strict else r"\ge"
            steps.add("Énumération des cas", "", rf"P(X {sign} Y) = \sum_{{x {sign} y}} P(X = x) P(Y = y) = {tex(p)}")
            return p
        if isinstance(a, Disc) or isinstance(b, Disc):
            d, c = (a, b) if isinstance(a, Disc) else (b, a)
            F = self.cdf(c)
            at = [(v, p, next(g for q0, q1, g in F if self.value(q0) <= self.value(v) <= self.value(q1)).subs(X, v)) for v, p in d.probs.items()]
            p = sum((p * (g if d is a else 1 - g) for _, p, g in at), sp.Integer(0))
            rule = r"P(X > Y) = \sum_{x} P(X = x) F_Y(x)" if d is a else r"P(X > Y) = \sum_{y} P(Y = y) \left(1-F_X(y)\right)"
            lines = [f"F_{'Y' if d is a else 'X'}(x) = {show(g)}{self.interval('x', q0, q1)}" for q0, q1, g in F if g.has(X)]
            terms = [rf"{show(p)} \times {show(g if d is a else 1 - g)}" for _, p, g in at]
            steps.add("Formule des probabilités totales" if len(at) > 1 else "Répartition",
                      "On fixe la valeur de l'entrée discrète, puis on additionne." if len(at) > 1 else "", *lines,
                      *([rule, "= " + " + ".join(terms[:4]) + (r" + \ldots" if len(terms) > 4 else "")] if len(at) > 1 else []),
                      rf"P(X > Y) \approx {num(self.value(p))}" if len(at) > 1 or p.has(Phi) else f"P(X > Y) = {tex(p)}")
            return p
        if isinstance(a, Gauss) or isinstance(b, Gauss):
            raise NoDerivation("Comparaison sans forme simple.")
        F = self.cdf(b)
        total, lines = sp.Integer(0), []
        for (a0, a1, f), (b0, b1, G) in itertools.product(a.pieces, F):
            lo, hi = max((a0, b0), key=self.value), min((a1, b1), key=self.value)
            if G == 0 or self.value(lo) >= self.value(hi):
                continue
            part = self.integrate(f * G, X, lo, hi)
            total += part
            lines.append(rf"\int_{{{tex(lo)}}}^{{{tex(hi)}}} {_group(tidy(f * G))} \, dx = {tex(part)}")
        total = sp.simplify(total)
        steps.add("Conditionnement par X", "Pour chaque valeur x, Y doit être plus petit.",
                  r"P(X > Y) = \int f_X(x) F_Y(x) \, dx", *[f"F_Y(x) = {show(G)}{self.interval('x', p, q)}" for p, q, G in F if G.has(X)],
                  *lines, f"P(X > Y) = {tex(total)}")
        return total

    def _level(self, law, p, side, steps):
        """Seuil s avec P(X > s) = p, ou P(X < s) = p."""
        sign = ">" if side == "above" else "<"
        below = 1 - p if side == "above" else p
        if isinstance(law, Gauss):
            s = law.mean + sp.sqrt(law.var) * (NormalInv(p) if side == "above" else -NormalInv(p))
            steps.add("Équation du seuil", "", rf"P(X {sign} s) = {tex(p)}", rf"s = {tex(s)}", *notes(s))
            return s
        if not isinstance(law, Dens):
            raise NoDerivation("Seuil développé seulement pour une loi continue.")
        level = self.value(below)
        for a, b, F in self.cdf(law):
            if not F.has(X):
                continue
            ends = [self.value(sp.limit(F, X, c)) if c in (sp.oo, -sp.oo) else self.value(F.subs(X, c)) for c in (a, b)]
            if ends[0] - 1e-12 <= level <= ends[1] + 1e-12:
                x = sp.Symbol("s", positive=True) if self.value(a) >= 0 else sp.Symbol("s", real=True)
                for s in _invert(F.subs(X, x), below, x):
                    if self.value(a) - 1e-9 <= self.value(s) <= self.value(b) + 1e-9:
                        steps.add("Équation du seuil", "On inverse la répartition.", rf"P(X {sign} s) = {tex(p)}",
                                  f"F_X(s) = {show(F.subs(X, x))} = {tex(below)}", f"s = {show(s)}")
                        return s
        raise NoDerivation("Le seuil n'a pas de forme simple.")

    def _threshold(self, node, steps):
        law, = self._inputs(node, steps)
        return Const(self._level(law, to_sympy(node.literal[1][0]), node.params["side"], steps))

    def _detect(self, node, steps):
        laws = []
        for n, side, name in zip(node.inputs, ("Bruit seul (H0)", "Avec signal (H1)"), ("H_0", "H_1")):
            own = Steps()
            laws.append(self.law(n, own))
            if n.op == "source" or not own.items:
                own.items = []
                own.add("loi de départ", "", *self.density_lines(laws[-1], name, "x"))
            for i in own.items:
                title = i["title"]
                steps.add(f"{side} : {title[0].lower()}{title[1:]}", i["text"], *i["lines"])
        h0, h1 = laws
        s = self._level(h0, to_sympy(node.literal[1][0]), "above", steps)
        steps.items[-1]["text"] = "Il ne dépend que du bruit : on inverse la répartition sous H0, avec la fausse alarme voulue."
        steps.items[-1]["lines"] = [i.replace("P(X", "P(Z").replace("F_X", "F_{H_0}") for i in steps.items[-1]["lines"]]
        if not isinstance(h1, Dens):
            steps.add("Détection", "On applique ce seuil à H1, notée X.")
            return self._bernoulli(self._above(h1, Const(s), steps))
        F = next((g for a, b, g in self.cdf(h1) if self.value(a) <= self.value(s) <= self.value(b)), None)
        if F is None:
            raise NoDerivation("Le seuil sort des valeurs possibles avec signal.")
        p = 1 - F.subs(X, s)
        p = p if p.has(MarcumQ) else sp.simplify(p)
        steps.add("Probabilité de détection", "On applique ce seuil à la loi avec signal.", r"P_D = P(Z > s \mid H_1)",
                  f"P_D = {show(p)}{self.about(p)}")
        return self._bernoulli(p)

    # --- conclusion ---------------------------------------------------------
    def _conclude(self, law, steps, name):
        """Ajoute espérance et variance ; les renvoie, ou None sans forme simple."""
        if isinstance(law, Const):
            steps.add("Valeur", "", rf"{name} = {show(law.value)}{self.about(law.value)}")
            return law.value, sp.Integer(0)
        if isinstance(law, Disc):
            if set(law.probs) == {0, 1}:
                p = law.probs[sp.Integer(1)]
                steps.add("Espérance", "La sortie vaut 0 ou 1 : son espérance est la probabilité que le test soit vrai.",
                          rf"E[{name}] \approx {num(self.value(p))}")
                return p, p * (1 - p)
            mean = sum(v * p for v, p in law.probs.items())
            var = sum((v - mean) ** 2 * p for v, p in law.probs.items())
            steps.add("Espérance et variance", "", rf"E[{name}] = \sum v \, P({name} = v) = {tex(mean)}{self.about(mean)}",
                      rf"\text{{Var}}({name}) = {tex(var)}{self.about(var)}")
            return mean, var
        if isinstance(law, Gauss):
            if self.node.op == "source":
                f = gauss_density(law)
                mean, square = (sp.simplify(sp.integrate(X ** k * f, (X, -sp.oo, sp.oo), conds="none")) for k in (1, 2))
                law = Gauss(mean, sp.simplify(square - mean ** 2))
        elif not law.moments:
            try:
                mean, square = (sum(self.integrate(X ** k * f, X, a, b) for a, b, f in law.pieces) for k in (1, 2))
            except NoDerivation:
                steps.add("Espérance", "L'intégrale n'a pas de forme simple : sa valeur vient du calcul numérique.")
                return None
            law.moments = sp.simplify(mean), sp.simplify(square - mean ** 2)
        mean, var = law.moments if isinstance(law, Dens) else (law.mean, law.var)
        x = name.lower()
        steps.add("Espérance et variance", "",
                  rf"E[{name}] = \int {x} f_{name}({x}) \, d{x} = {tex(mean)}{self.about(mean)}",
                  rf"\text{{Var}}({name}) = E[{name}^{{2}}]-E[{name}]^{{2}} = {tex(var)}{self.about(var)}")
        return mean, var

    def _check(self, law, moments, engine):
        """Compare au moteur : espérance, écart-type et répartition. Refuse tout désaccord."""
        if self.node.op == "threshold":     # la probabilité au seuil est mieux connue que le seuil
            x, p, side = self.node.inputs[0], float(self.node.literal[1][0]), self.node.params["side"]
            of, = evaluate([x])
            tol = 1e-3 * p if of.exact else 6 / math.sqrt(len(of.samples))
            return abs(float(of.cdf(self.value(law.value))) - (1 - p if side == "above" else p)) <= tol
        scale = max(float(engine.std), 1e-300)
        if engine.exact:
            tol = 1e-5          # précision des intégrales numériques du moteur
        else:
            tol = 6 / math.sqrt(len(engine.samples))
        if moments and math.isfinite(engine.mean) and math.isfinite(engine.std):
            mean, std = self.value(moments[0]), math.sqrt(max(self.value(moments[1]), 0))
            size = max(scale, abs(engine.mean) if engine.exact else 0)
            if abs(mean - engine.mean) > tol * size or abs(std - engine.std) > (tol if engine.exact else 10 * tol) * size:
                return False
        if isinstance(law, Dens):
            points = np.asarray(engine.quantile(np.array([0.1, 0.35, 0.6, 0.9])), float)
            f = [(self.value(a), self.value(b), sp.lambdify(X, g.subs(self.values), ["scipy", {"Phi": ndtr}])) for a, b, g in law.pieces]
            for x in points:
                got = sum(quad(g, a, min(b, x), limit=200)[0] for a, b, g in f if a < x)
                if not abs(got - float(engine.cdf(x))) <= max(tol, 1e-5):
                    return False
        if isinstance(law, Disc):
            total = 0.0
            for v, p in sorted(law.probs.items(), key=lambda c: self.value(c[0])):
                total += self.value(p)
                if abs(total - float(engine.cdf(self.value(v)))) > max(tol, 1e-9):
                    return False
        return True

    def run(self, engine=None):
        steps = Steps()
        law = self.law(self.node, steps)
        moments = self._conclude(law, steps, "X" if self.node.op == "source" else "Z")
        if engine is None:
            engine = evaluate([self.node], solver=ExactSolver())[0]
        if isinstance(engine, ValueError):
            raise engine
        if getattr(engine, "rule", None):       # règle apprise par ce même module : la juger sur des tirages
            engine = Samples(Sampler(200_000, 0).sample(self.node))
        if not self._check(law, moments, engine):
            raise NoDerivation("Le développement ne redonne pas le résultat du moteur : il n'est pas affiché.")
        how = "calcul exact du moteur" if engine.exact else f"simulation ({len(engine.samples):,} tirages)".replace(",", " ")
        return {"steps": steps.items, "check": f"Résultat comparé au {how} : accord." if engine.exact else f"Résultat comparé à la {how} : accord."}


def _invert(f, y, x):
    """Solutions de f(x) = y, en défaisant une opération à la fois."""
    if f == x:
        return [y]
    if f.is_Add or f.is_Mul:
        fixed, rest = f.as_independent(x)
        if fixed != (0 if f.is_Add else 1):
            return _invert(rest, y - fixed if f.is_Add else y / fixed, x)
    if isinstance(f, sp.exp):
        return _invert(f.args[0], sp.log(y), x)
    if isinstance(f, sp.log):
        return _invert(f.args[0], sp.exp(y), x)
    if f.is_Pow and not f.exp.has(x) and f.base != x:
        return _invert(f.base, y ** (1 / f.exp), x)
    if f.is_polynomial(x) and sp.degree(f, x) <= 2:
        return sp.solve(sp.Eq(f, y), x)
    return []


def _fraction(p):
    q = Fraction(float(p)).limit_denominator(10_000)
    return sp.Rational(q.numerator, q.denominator) if abs(float(q) - p) < 1e-12 else sp.Rational(f"{p:.12g}")


def _between(a, b):
    if math.isinf(a) and math.isinf(b):
        return 0.0
    return b - 1 if math.isinf(a) else a + 1 if math.isinf(b) else (a + b) / 2


def _group(e):
    """LaTeX, entre parenthèses si c'est une somme ou un nombre négatif."""
    out = show(e)
    return rf"\left({out}\right)" if e.is_Add or out.startswith("-") else out


def _exp(e):
    return rf"e^{{{show(e)}}}" if e != 0 else "1"


class _Late(BaseException):
    """Hors de portée des `except Exception` de SymPy."""


@contextmanager
def _deadline(seconds):
    """Interrompt un calcul trop long, y compris dans le navigateur, où il n'y a ni signal ni processus."""
    end, before = time.monotonic() + seconds, sys.getprofile()

    def watch(*_):
        if time.monotonic() > end:
            raise _Late
    sys.setprofile(watch)
    try:
        yield
    finally:
        sys.setprofile(before)


def rule_for(key, values, seconds=20):
    """Règle générale d'une forme type (voir rules.py), avec des lettres pour paramètres."""
    letters = [sp.Symbol(n, positive=True) for n in rules.LETTERS[:len(values)]]
    d, left = Derivation(None), iter(letters)
    if sum(2 if p == "Uab" else 1 for p in key.replace("*", " ").split()) != len(values):
        raise ValueError("Forme inconnue.")
    d.values = dict(zip(letters, values))
    product, laws, zero = key.startswith(("U0b", "Uab")), [], sp.Integer(0)
    for part in key.split("*" if product else " "):
        if part in ("U", "U0b", "Uab"):
            lo = next(left) if part == "Uab" else zero
            hi = next(left)
            laws.append(Dens([(lo, hi, 1 / (hi - lo))]))
        elif part.lstrip("-") in {f"G{k}" for k in range(1, rules.MAX_SHAPE + 1)}:
            k, t = int(part[-1]), next(left)
            law = Dens([(zero, sp.oo, X ** (k - 1) * sp.exp(-X / t) / (sp.factorial(k - 1) * t ** k))])
            laws.append(d._affine(law, sp.Integer(-1), zero) if part[0] == "-" else law)
        else:
            raise ValueError("Forme inconnue.")
    try:
        with _deadline(seconds):
            law = d._fold(laws, Steps(), lambda a, b, s: d._convolve(a, b, s, product))
            pieces = [p for p in d.cdf(law) if p[2].has(X)]
    except _Late:
        raise NoDerivation("Calcul trop long pour SymPy.") from None
    except (StopIteration, NotImplementedError, TypeError, AttributeError, ZeroDivisionError, OverflowError, RecursionError) as e:
        raise NoDerivation("SymPy n'a pas trouvé de forme simple.") from e
    out = []
    for (a, b, F), (_, _, f) in zip(pieces, law.pieces):
        s = sp.Symbol("@x@")
        text = "f(@x@) = " + sp.latex(f.subs(X, s), ln_notation=True, symbol_names={s: "@x@"}) + d.interval("@x@", a, b)
        out.append([str(a), str(b), str(F), text])
    return {"key": key, "example": list(values), "conditions": sorted([c, v] for c, v in d.conditions.items()), "pieces": out}


def derive(node, engine=None, seconds=20):
    """Étapes du calcul de `node` : {"steps": [{"title", "text", "lines"}], "check", …}.

    Lève `NoDerivation` (une ValueError) si le bloc n'a pas de développement, ou si le résultat
    ne concorde pas avec celui du moteur.
    """
    try:
        with _deadline(seconds):
            return Derivation(node).run(engine)
    except _Late:
        raise NoDerivation("Calcul trop long pour SymPy : essaie avec moins de tirages ou d'entrées.") from None
    except (NotImplementedError, TypeError, AttributeError, ZeroDivisionError, OverflowError, RecursionError) as e:
        raise NoDerivation("SymPy n'a pas trouvé de forme simple pour ce bloc.") from e
