"""Le plus grand ou le plus petit de deux lois normales liées, par exemple X et X + Z, ou X et 2X.

Une densité exacte existe : on regarde laquelle des deux entrées vaut x, et la chance que l'autre soit du bon côté.
Quand les deux viennent du même tirage Z, tout se lit sur Z : la répartition est faite de deux morceaux.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr, owens_t

from .laws import Continuous

SAME = 1e-12          # corrélation de ±1, à l'arrondi près


def _both_below(h, k, rho):
    """P(U ≤ h et V ≤ k) pour deux lois normales centrées réduites de corrélation rho (formule d'Owen)."""
    h, k = np.broadcast_arrays(np.asarray(h, float), np.asarray(k, float))
    root = math.sqrt((1 - rho) * (1 + rho))

    def part(a, b):          # T(a, (b/a − rho)/root), avec sa limite en 0
        safe = np.where(a == 0, 1, a)
        return np.where(a == 0, np.sign(b) / 4, owens_t(safe, (b - rho * a) / (safe * root)))
    apart = (h * k < 0) | (h * k == 0) & (h + k < 0)
    with np.errstate(invalid="ignore", over="ignore"):
        inside = (ndtr(h) + ndtr(k)) / 2 - part(h, k) - part(k, h) - apart / 2
    corner = (h == 0) & (k == 0)
    return np.clip(np.where(corner, .25 + math.asin(rho) / (2 * math.pi), inside), 0, 1)


def law(mean, cov, greatest):
    """Loi du plus grand (ou du plus petit) de deux normales ; None si l'une des deux est fixe."""
    (a, b), (va, vb), c = map(float, mean), map(float, np.diag(cov)), float(cov[0][1])
    if min(va, vb) <= 0:
        return None
    sa, sb = math.sqrt(va), math.sqrt(vb)
    rho = c / (sa * sb)
    if not greatest:          # min(A, B) = −max(−A, −B)
        a, b = -a, -b
    first, second = (lambda x: (np.asarray(x, float) - a) / sa), (lambda x: (np.asarray(x, float) - b) / sb)
    low = -math.inf
    if rho >= 1 - SAME:
        under, over = lambda x: ndtr(np.minimum(first(x), second(x))), lambda x: ndtr(-np.minimum(first(x), second(x)))
    elif rho <= -1 + SAME:
        low = (a * sb + b * sa) / (sa + sb)
        under, over = lambda x: np.maximum(ndtr(first(x)) - ndtr(-second(x)), 0), lambda x: np.minimum(ndtr(-first(x)) + ndtr(-second(x)), 1)
    else:
        under = lambda x: _both_below(first(x), second(x), rho)
        over = lambda x: np.clip(ndtr(-first(x)) + ndtr(-second(x)) - _both_below(-first(x), -second(x), rho), 0, 1)
    if greatest:
        out = Continuous(under, low, math.inf, S=over, cost=4)
    else:
        out = Continuous(lambda x: over(-np.asarray(x, float)), -math.inf, -low, S=lambda x: under(-np.asarray(x, float)), cost=4)
    out.pair = [float(m) for m in mean], [va, vb, c], greatest
    return out


def lines(means, covs, greatest, env, write):
    """Formules LaTeX. `write` écrit une expression ; `env` : valeurs actuelles des variables, pour choisir les morceaux."""
    import sympy as sp

    from .derivation import Phi
    x = sp.Symbol("x", real=True)
    (a, b), (va, vb, c) = means, covs
    value = lambda e: float(sp.N(sp.sympify(e).subs(env)))
    sa, sb = sp.sqrt(va), sp.sqrt(vb)
    rho = value(c) / math.sqrt(value(va) * value(vb))
    f = lambda e: write(sp.simplify(e))

    def cdf(m, s, up=False):
        return rf"\Phi\left({f((m - x) / s if up else (x - m) / s)}\right)"
    if abs(rho) >= 1 - SAME:
        if rho > 0:
            if abs(value(sa) - value(sb)) < 1e-12 * value(sa):          # la même loi, décalée
                wins = a if (value(a) >= value(b)) == greatest else b
                return [f"F(x) = {cdf(wins, sa)}"]
            cut = (a * sb - b * sa) / (sb - sa)
            wide, narrow = ((a, sa), (b, sb)) if value(sa) > value(sb) else ((b, sb), (a, sa))
            left, right = (narrow, wide) if greatest else (wide, narrow)
            return [rf"F(x) = {cdf(*left)},\; x \le {f(cut)}", rf"F(x) = {cdf(*right)},\; x \ge {f(cut)}"]
        cut = f((a * sb + b * sa) / (sa + sb))
        if greatest:
            return [rf"F(x) = {cdf(a, sa)} - {cdf(b, sb, True)},\; x \ge {cut}"]
        return [rf"F(x) = {cdf(a, sa)} + {cdf(b, sb)},\; x \le {cut}"]

    def half(m, v, s, other, w):          # cette entrée vaut x, l'autre est du bon côté
        rest = (x - other - c / v * (x - m)) / sp.sqrt(sp.simplify(w - c ** 2 / v))
        rest = sp.simplify(rest if greatest else -rest)
        at, chance = f((x - m) / s), sp.Rational(1, 2) if rest == 0 else None
        size = f(s * (2 if chance else 1))
        return (r"\frac{1}{" + size + "} " if size != "1" else "") + rf"\varphi\left({at}\right)" + ("" if chance else rf" \, \Phi\left({f(rest)}\right)")
    return ["f(x) = " + half(a, va, sa, b, vb) + " + " + half(b, vb, sb, a, va), r"\varphi(t) = \frac{1}{\sqrt{2\pi}} e^{-\frac{t^2}{2}}"]


def literal(node, solver):
    """Les mêmes formules avec les variables du projet ; None sans variable."""
    import sympy as sp

    from .literal import tex, values_of
    if node.op != "kth" or len(node.inputs) != 2 or getattr(solver.solver.law(node), "pair", None) is None:
        return None
    forms = [solver._form(i) for i in node.inputs]
    if None in forms:
        return None
    laws = {n: solver.law(n) for t, _ in forms for n in t}
    if any(l[0] != "normal" for l in laws.values()):
        return None
    means = [sp.simplify(c + sp.Add(*(k * laws[n][1] for n, k in t.items()))) for t, c in forms]
    over = lambda s, t: sp.simplify(sp.Add(*(k * t.get(n, 0) * laws[n][2] for n, k in s.items())))
    (s, _), (t, _) = forms
    covs = over(s, s), over(t, t), over(s, t)
    if not any(sp.sympify(e).free_symbols for e in (*means, *covs)):
        return None
    return lines(means, covs, node.params["k"] == 1, values_of(node), tex)
