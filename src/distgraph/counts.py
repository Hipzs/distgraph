"""Dé, Poisson, binomiale ou géométrique sachant un seuil : probabilité, loi et moyenne écrites avec les variables.

Ces lois ne prennent que des valeurs entières : « X > k » veut dire « X ≥ k + 1 », et « X > 2,5 » veut dire « X ≥ 3 ».
"""
from __future__ import annotations

import math
import re

import mpmath
import sympy as sp
from scipy import stats

from .literal import _wrapped, values_of
from .literal import tex as latex
from .variables import to_sympy

LAWS = {"poisson": 0, "binom": 0, "geom": 1, "die": 1}          # la plus petite valeur possible
I = sp.Symbol("i", positive=True)
AT = sp.Symbol("x", positive=True)


def tex(e):
    return latex(e).replace(r"\left\lfloor{", r"\lfloor ").replace(r"}\right\rfloor", r" \rfloor")


def _minus(first, minus):
    """« first − minus », dans cet ordre."""
    if minus == 0 or first.is_number and minus.is_number:
        return tex(first - minus)
    if first.is_number and (minus + first).is_Add:          # 6 − (k − 1) : on regroupe les nombres
        number, letters = minus.as_coeff_Add()
        first, minus = first - number, letters
    away = re.sub(r" ([+-]) ", r"\1", tex(-minus)).replace("- ", "-", 1)
    return tex(first) + (away if away.startswith("-") else "+" + away)


def _power(base, first, minus):
    """base^(first − minus), dans cet ordre."""
    if base == 1:
        return "1"
    body = tex(base)
    body = body if body.isalnum() else rf"\left({body}\right)"
    return rf"{body}^{{{_minus(first, minus)}}}"


def _times(k, weight):
    """k · poids, le nombre devant."""
    return "" if k == 0 else tex(weight) if k == 1 else rf"{_wrapped(tex(k))} {tex(weight)}"


class Count(sp.Function):
    """P(low ≤ N ≤ high) pour une loi de Poisson (m) ou binomiale (n, p)."""

    def _eval_is_real(self):
        return True

    def _eval_evalf(self, prec):
        low, high, *p = (a.evalf() for a in self.args)
        if not all(v.is_number for v in (low, high, *p)):
            return None
        law = stats.poisson(float(p[0])) if len(p) == 1 else stats.binom(round(float(p[0])), float(p[1]))
        a, b = float(low), float(high)
        out = law.sf(a - 1) - law.sf(b) if a > law.mean() else law.cdf(b) - law.cdf(a - 1)
        return sp.Float(float(out)) if out > 1e-290 else sp.Float(self._far(a, b, *map(float, p)))

    @staticmethod
    def _far(a, b, m, p=None):
        """Très loin, un nombre ordinaire vaudrait 0 : on passe par les fonctions gamma et bêta incomplètes."""
        if p is None:
            over = lambda k: mpmath.mpf(1) if k <= 0 else mpmath.mpf(0) if math.isinf(k) else mpmath.gammainc(k, 0, m, regularized=True)
        else:
            over = lambda k: mpmath.mpf(1) if k <= 0 else mpmath.mpf(0) if k > m else mpmath.betainc(k, m - k + 1, 0, p, regularized=True)
        return over(a) - over(b + 1) if b >= a else mpmath.mpf(0)


def _ends(cond, x, solver, no=False):
    """(plus petite, plus grande) valeur entière gardée par la condition ; None si elle n'est pas un intervalle de X."""
    if cond.op in ("gt", "ge", "eq") and x in cond.inputs and cond.inputs[0] is not cond.inputs[1]:
        left = cond.inputs[0] is x
        c = solver.law(cond.inputs[1 if left else 0])
        if not c or c[0] != "const":
            return None
        c, value = c[1], float(solver.solver.law(cond.inputs[1 if left else 0]).values[0])
        whole = value == math.floor(value)
        if cond.op == "eq":
            return (c, c) if whole and not no else None
        above, reached = left != no, (cond.op == "ge") != no
        if not whole:
            return (sp.floor(c) + 1, None) if above else (None, sp.floor(c))
        return (c if reached else c + 1, None) if above else (None, c if reached else c - 1)
    if cond.op == "sub" and (solver.law(cond.inputs[0]) or ("", 0))[1] == 1:
        return _ends(cond.inputs[1], x, solver, not no)
    if cond.op in ("kth", "mul") and len(cond.inputs) == 2:
        every = cond.op == "mul" or cond.params["k"] == 2
        parts = [_ends(i, x, solver, no) for i in cond.inputs]
        if every != no and None not in parts:
            low, high = ([p[k] for p in parts if p[k] is not None] for k in (0, 1))
            return (low[0], high[0]) if len(low) == len(high) == 1 else None
    return None


def _family(x, law):
    """(nom, paramètres en nombres) ; un dé est la loi où 1, 2, …, n ont la même chance."""
    n = len(getattr(law, "values", ()))
    if n > 1 and (x.symbols or ("die",))[0] == "die" and law.values[0] == 1 and law.values[-1] == n and law.probs.max() - law.probs.min() < 1e-12:
        return "die", (n,)
    return getattr(law, "family", None)


def plain(node, solver):
    """Lignes d'une de ces lois, sans condition ; None si aucune variable n'intervient."""
    family = _family(node, solver.solver.law(node))
    if node.op != "source" or not node.symbols or not family or family[0] not in LAWS:
        return None
    p = [sp.nsimplify(to_sympy(a), rational=True) for a in node.symbols[1]]
    if family[0] == "die":
        return [rf"P(X=x) = \frac{{1}}{{{tex(p[0])}}},\; x \in \{{1,\, 2,\, \ldots,\, {tex(p[0])}\}}"]
    letter = {"poisson": "P", "binom": "B", "geom": "G"}[family[0]]
    law = Counted((family[0], *p), None, None, False, point=False)
    return [rf"X \sim \mathcal{{{letter}}}\left({f',{chr(92)}, '.join(map(tex, p))}\right)", f"P(X=x) = {law.chance_of(AT)}" + (r",\; x \ge 1" if family[0] == "geom" else "")]


def law_of(x, solver):
    """(nom, paramètres avec les lettres) d'une de ces lois, sinon None."""
    if x.op != "source" or x.dim:
        return None
    family = _family(x, solver.solver.law(x))
    if not family or family[0] not in LAWS:
        return None
    return (family[0], *(sp.nsimplify(to_sympy(a), rational=True) for a in (x.symbols[1] if x.symbols else family[1])))


def counted(node, solver):
    """`Counted` si `node` est une de ces lois sachant des seuils fixes, sinon None."""
    x, cond = node.inputs
    law = law_of(x, solver)
    if not law:
        return None
    ends, outside = _ends(cond, x, solver), False
    if not ends:
        ends, outside = _ends(cond, x, solver, no=True), True
        if not ends or None in ends:
            return None
    return keep(law, ends, outside, values_of(node))


def keep(law, ends, outside, env):
    """La loi gardée entre deux bornes ; None si la condition ne retire rien."""
    if not law:
        return None
    first, last = LAWS[law[0]], float(law[1].subs(env)) if law[0] in ("binom", "die") else math.inf
    low, high = ends
    if not outside and low is high:
        return Counted(law, low, high, False)
    low = low if low is not None and float(low.subs(env)) > first else None
    high = high if high is not None and float(high.subs(env)) < last else None
    if outside and None in (low, high):          # un des deux côtés est vide
        low, high, outside = high + 1 if high is not None else None, low - 1 if low is not None else None, False
    return Counted(law, low, high, outside) if (low, high) != (None, None) else None


class Counted:
    """Une loi (nom, paramètres) gardée de `low` à `high` compris (None : pas de borne), ou en dehors."""

    def __init__(self, law, low, high, outside, point=None):
        self.front, self.who = None, "X"          # moyenne d'une part du total : voir `others`
        (self.name, *self.p), self.low, self.high, self.outside = law, low, high, outside
        self.point = not outside and low is high if point is None else point
        if self.name == "die" and not self.point:          # nombre de faces gardées
            within = (self.p[0] if high is None else high) - (1 if low is None else low) + 1
            self.faces = self.p[0] - within if outside else within
            most = self.p[0] if high is None else high
            self.size = _minus(self.p[0], high - low + 1) if outside else tex(most) if low is None else _minus(most, low - 1)
        if self.name == "geom":
            self.before = lambda: None if low is None else (1 - self.p[0]) ** (low - 1)          # P(X ≥ low)
            self.after = lambda: None if high is None else (1 - self.p[0]) ** high                # P(X > high)

    # --- écritures ---------------------------------------------------------
    def chance_of(self, v):
        """P(X = v) avec les lettres."""
        if self.name == "die":
            return rf"\frac{{1}}{{{tex(self.p[0])}}}"
        if self.name == "poisson":
            return rf"\frac{{{tex(self.p[0] ** v)}}}{{{tex(v)}!}} {tex(sp.exp(-self.p[0]))}"
        if self.name == "binom":
            n, p = self.p
            return rf"\binom{{{tex(n)}}}{{{tex(v)}}} {tex(p ** v)} \cdot {_power(1 - p, n, v)}"
        return rf"{_wrapped(tex(self.p[0]))} \cdot {_power(1 - self.p[0], v, sp.Integer(1))}"

    def mass(self):
        """P(condition) avec les lettres."""
        if self.point:
            return self.chance_of(self.low)
        if self.name == "die":
            return rf"\frac{{{self.size}}}{{{tex(self.p[0])}}}" if self.faces.free_symbols else tex(self.faces / self.p[0])
        if self.name == "geom":
            a, b = (e if e is None else tex(e) for e in (self.before(), self.after()))
            return f"1-{a}+{b}" if self.outside else a if b is None else f"1-{b}" if a is None else f"{a}-{b}"
        total = lambda a, b: rf"\sum_{{i={a}}}^{{{b}}} {self.chance_of(I)}"
        if self.outside:
            return "1-" + total(tex(self.low), tex(self.high))
        if self.high is None:
            return total(tex(self.low), tex(self.p[0])) if self.name == "binom" else "1-" + total(0, tex(self.low - 1))
        return total(0 if self.low is None else tex(self.low), tex(self.high))

    def law(self, c, where):
        """Loi de X sachant la condition c."""
        if self.name == "die":
            return rf"P(X=x \mid {c}) = \frac{{1}}{{{self.size}}},\; {where}"
        if self.name == "geom" and self.high is None:          # sans mémoire : la même loi, décalée
            return rf"P(X=x \mid {c}) = {_wrapped(tex(self.p[0]))} \cdot {_power(1 - self.p[0], AT, self.low)},\; {where}"
        return rf"P(X=x \mid {c}) = \frac{{1}}{{P({c})}} \cdot {self.chance_of(AT)},\; {where}"

    # --- moyenne -----------------------------------------------------------
    def _between(self, low, high, params):
        return Count(sp.Integer(0) if low is None else low, sp.oo if high is None else high, *params)

    def mean(self):
        low, high = self.low, self.high
        if self.point:
            return low
        if self.name == "die":
            n, first, last = self.p[0], 1 if low is None else low, self.p[0] if high is None else high
            return (n * (n + 1) - (first + last) * (last - first + 1)) / (2 * self.faces) if self.outside else (first + last) / 2
        if self.name == "geom":
            a, b, m = self.before(), self.after(), 1 / self.p[0]
            up = 0 if a is None else (low - 1) * a
            down = 0 if b is None else high * b
            a, b = 1 if a is None else a, 0 if b is None else b
            return low - 1 + m if high is None else m - (up - down) / (1 - a + b) if self.outside else m + (up - down) / (a - b)
        front, moved = (self.p[0], self.p) if self.name == "poisson" else (self.p[0] * self.p[1], [self.p[0] - 1, self.p[1]])
        kept = self._between(low, high, self.p)
        shifted = self._between(low and low - 1, high if high is None else high - 1, moved)
        return front * ((1 - shifted) / (1 - kept) if self.outside else shifted / kept)

    def line(self, P):
        """La moyenne, à partir de P, la probabilité de la condition."""
        low, high = self.low, self.high
        if self.point:
            return tex(low)
        if self.name == "die":
            n = self.p[0]
            if self.outside:
                return rf"\frac{{{tex(n * (n + 1))}-{_wrapped(tex(low + high))} \, {_wrapped(_minus(high, low - 1))}}}{{2 \, {_wrapped(self.size)}}}"
            return rf"\frac{{{tex(2 * self.mean())}}}{{2}}" if self.mean().free_symbols else tex(self.mean())
        if self.name == "geom":
            if high is None:
                return tex(low - 1 + 1 / self.p[0])
            m, down = tex(1 / self.p[0]), _times(high, self.after())
            if low is None:
                return rf"{m} - \frac{{{down}}}{{{P}}}"
            up = _times(low - 1, self.before())
            top = f"{down}-{_wrapped(up)}" if self.outside else f"{up}-{_wrapped(down)}"
            return rf"{m} + \frac{{{top}}}{{{P}}}"
        name, front = (self.who, self.p[0]) if self.name == "poisson" else (self._moved(), self.p[0] * self.p[1])
        front = front if self.front is None else self.front
        a, b = (e if e is None else tex(e - 1) for e in (low, high))
        shifted = rf"{name} \ge {a}" if b is None else rf"{name} \le {b}" if a is None else rf"{a} \le {name} \le {b}"
        return rf"{_wrapped(tex(front))} \, \frac{{{f'1-P({shifted})' if self.outside else f'P({shifted})'}}}{{{P}}}"

    def note(self):
        """Sens de Y (moyenne d'une binomiale) et de ⌊k⌋ ; None s'il n'y a rien à expliquer."""
        cut = next((f for e in (self.low, self.high) if e is not None for f in e.atoms(sp.floor)), None)
        parts = [self._other(), rf"{tex(cut)} \text{{ : partie entière de }} {tex(cut.args[0])}" if cut is not None else None]
        return r",\; ".join(filter(None, parts)) or None

    def _moved(self):
        return "Y" if self.who == "X" else "W"

    def _other(self):
        return rf"{self._moved()} \sim \mathcal{{B}}\left({tex(self.p[0] - 1)},\, {tex(self.p[1])}\right)" if self.name == "binom" and not self.point else None
