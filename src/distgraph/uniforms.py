"""Somme ou différence de deux uniformes indépendantes : densité en trapèze (en triangle si les largeurs sont égales),
et loi de X sachant X + Y dépasse un seuil. Tout s'écrit avec les variables.

Les formules changent quand le seuil passe un des coins du trapèze : on écrit celle des valeurs actuelles, et où elle vaut.
"""
from __future__ import annotations

import sympy as sp

from .literal import tex

T = sp.Symbol("x", real=True)


def spans(form, solver, env):
    """[(a, b)] pour chaque bloc multiplié par son coefficient, si ce sont deux uniformes ; sinon None."""
    if len(form) != 2:
        return None
    laws = [(solver.law(n), k) for n, k in form.items()]
    if not all(l and l[0] == "uniform" for l, _ in laws):
        return None
    return [(k * l[1], k * l[2]) if _number(k, env) > 0 else (k * l[2], k * l[1]) for l, k in laws]


def _number(e, env):
    return float(sp.N(sp.sympify(e).subs(env)))


def _product(factors):
    """« (a − 1) (m − b) », « m² » : un produit de longueurs, chacune dans l'ordre qui la rend positive."""
    if sp.simplify(factors[0] - factors[1]) == 0:
        return tex(factors[0]) + "^{2}" if factors[0].is_Atom else rf"\left({tex(factors[0])}\right)^{{2}}"
    if not any(f.is_Add for f in factors):
        return tex(sp.Mul(*factors))
    return " ".join(rf"\left({tex(f)}\right)" if f.is_Add else tex(f) for f in factors if f != 1)


def _gap(e):
    """e ≤ 0 écrit « a ≤ b »."""
    terms = sp.Add.make_args(sp.expand(e))
    minus = [t for t in terms if t.could_extract_minus_sign()]
    return rf"{tex(sp.Add(*(t for t in terms if t not in minus)))} \le {tex(-sp.Add(*minus))}"


class Pair:
    """X + Y avec X entre a et b, Y entre c et d."""

    def __init__(self, x, y, env):
        (self.a, self.b), (c, d), self.env = x, y, env
        self.wide, self.other = self.b - self.a, d - c
        self.corners = [(self.a + c, "start"), (self.a + d, "y"), (self.b + c, "x"), (self.b + d, "end")]
        self.size = self.wide * self.other

    def value(self, e):
        return _number(e, self.env)

    def below(self, t):
        """(P(X + Y < t), moyenne de X − a comptée seulement là), avec la formule qui vaut pour la valeur actuelle de t."""
        p = m = sp.Integer(0)
        for corner, kind in self.corners:
            if self.value(t) <= self.value(corner):
                continue
            over, sign = t - corner, -1 if kind in ("x", "y") else 1
            p += sign * over ** 2 / 2
            m += sign * (over ** 3 / 6 + (self.wide * over ** 2 / 2 if kind in ("x", "end") else 0))
        return p / self.size, m / self.size

    def mirrored(self):
        """Le même problème vu depuis l'autre bout : −X − Y."""
        out = object.__new__(Pair)
        out.env, out.a, out.b, out.wide, out.other, out.size = self.env, -self.b, -self.a, self.wide, self.other, self.size
        names = {"start": "end", "end": "start", "x": "y", "y": "x"}
        out.corners = [(-corner, names[kind]) for corner, kind in self.corners]
        return out

    def part(self, t, above):
        """(P, moyenne de X comptée seulement là) au-dessus ou au-dessous de t, par le bout le plus simple."""
        corners = sum(self.value(t) > self.value(c) for c, _ in self.corners)
        pair, t = (self, t) if corners <= 2 else (self.mirrored(), -t)
        p, m = pair.below(t)
        m = pair.a * p + m
        if pair is not self:
            m = -m
        if (pair is not self) == above:
            return p, m, p
        return 1 - p, (self.a + self.b) / 2 - m, p

    def range(self, t):
        """Où la formule de t reste la même, en LaTeX ; None si t est hors du trapèze."""
        at = sorted(((self.value(c), i) for i, (c, _) in enumerate(self.corners)))
        here = self.value(t)
        if t == 0:          # X > Y : « a ≤ b » plutôt que « a − b ≤ 0 »
            rules = dict.fromkeys(_gap(-c if v > 0 else c) for (v, i) in at if v and (c := sp.expand(self.corners[i][0])).is_positive is None)
            return rf"\text{{valable pour }} {' , '.join(rules)}" if rules else None
        for (low, i), (high, j) in zip(at, at[1:]):
            if low <= here <= high and low < high:
                low, high = self.corners[i][0], self.corners[j][0]
                return rf"\text{{valable pour }} {tex(low)} \le {tex(t)} \le {tex(high)}"
        return None

    def _straight(self, e):
        """− (a − 1) (b − m) devient (a − 1) (m − b)."""
        if e.is_Mul and e.as_coeff_Mul()[0] < 0:
            for f in e.args:
                if f.is_Add and self.value(f) < 0:
                    return -e / f * sp.expand(-f)
        return e

    def quotient(self, e, under=""):
        """Une seule fraction, au dénominateur positif."""
        top, bottom = sp.fraction(sp.factor(sp.together(e)))
        if self.value(bottom) < 0:
            top, bottom = -top, -bottom
        top, bottom = self._straight(top), self._straight(bottom)
        if sp.expand(top).count_ops() < top.count_ops():
            top = sp.expand(top)
        below = " ".join(t for t in ("" if bottom == 1 else rf"\left({tex(bottom)}\right)" if under and bottom.is_Add else tex(bottom), under) if t)
        return rf"\frac{{{tex(top)}}}{{{below}}}" if below else tex(top)


def density_lines(form, shift, solver, env):
    """Densité de la somme : en une ligne, puis morceau par morceau."""
    both = spans(form, solver, env)
    if not both:
        return None
    pair = Pair(*both, env)
    start, left, right, end = (c + shift for c, _ in pair.corners)
    if pair.value(left) > pair.value(right):
        left, right = right, left
    area = _product([pair.wide, pair.other])
    if sp.simplify(pair.wide - pair.other) == 0:          # largeurs égales : un triangle
        middle = sp.simplify((start + end) / 2)
        gap = r"|x|" if middle == 0 else rf"\left|{tex(T - middle)}\right|"
        first, inside = rf"f(x) = \frac{{{tex(pair.wide)}-{gap}}}{{{area}}}", []
    else:
        first = rf"f(x) = \frac{{\min\left({tex(T - start)},\, {tex(pair.wide)},\, {tex(pair.other)},\, {tex(end - T)}\right)}}{{{area}}}"
        inside = [rf"f(x) = \frac{{1}}{{{tex(max(pair.wide, pair.other, key=pair.value))}}},\; {tex(left)} \le x \le {tex(right)}"]
    edge = lambda e: rf"f(x) = \frac{{{tex(e)}}}{{{area}}}"
    return [rf"{first},\; {tex(start)} \le x \le {tex(end)}", rf"{edge(T - start)},\; {tex(start)} \le x \le {tex(left)}", *inside,
            rf"{edge(end - T)},\; {tex(right)} \le x \le {tex(end)}"]


def given(pair, low, high, outside, k):
    """(moyenne de X, écriture à partir de P, P, P écrite, où c'est valable), sachant k X + Y entre deux bornes."""
    kept = lambda t: t if t is not None and pair.value(pair.corners[0][0]) < pair.value(t) < pair.value(pair.corners[3][0]) else None
    low, high = kept(low), kept(high)
    if low is None and high is None:
        return None
    if None in (low, high):
        t = high if low is None else low
        p, m, simple = pair.part(t, (low is not None) != outside)
        mass = pair.quotient(p) if simple == p else f"1-{pair.quotient(simple)}"
    else:
        (p, m, _), (q, n, _) = pair.part(low, True), pair.part(high, True)
        p, m = (1 - p + q, (pair.a + pair.b) / 2 - m + n) if outside else (p - q, m - n)
        mass = pair.quotient(p)
    closed = pair.quotient(m / p / k)
    line = (lambda P: closed) if len(closed) <= 90 else lambda P: pair.quotient(m / k, P)
    return m / p / k, line, p, mass, [where for t in (low, high) if t is not None and (where := pair.range(t))]
