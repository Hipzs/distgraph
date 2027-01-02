"""Formules littérales : les mêmes lois que le moteur, avec σ, A, n… au lieu des nombres.

`literal_law` suppose les entrées indépendantes sauf pour les combinaisons linéaires ;
chaque loi obtenue est ensuite comparée au calcul numérique, et abandonnée si elle
n'a pas la même espérance et le même écart-type.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache

import sympy as sp
from scipy import special, stats

from .engine import ExactSolver, NotExact
from .formulas import _divided, _equals, condition, density, independent, num, scaled
from .laws import Discrete
from .variables import to_sympy
from .writing import latex

HALF = sp.Rational(1, 2)


class Log10(sp.Function):
    """log10 gardé tel quel à l'affichage."""
    nargs = 1

    def _eval_is_real(self):
        return True

    def _eval_evalf(self, prec):
        return (sp.log(self.args[0]) / sp.log(10)).evalf(sp.core.evalf.prec_to_dps(prec))

    def _latex(self, printer, exp=None):
        body = rf"\log_{{10}}\left({printer._print(self.args[0])}\right)"
        return body if exp is None else rf"\left({body}\right)^{{{exp}}}"


class StudentCdf(sp.Function):
    """F_ν(t) : répartition de la loi de Student."""

    def _eval_is_real(self):
        return True

    def _eval_evalf(self, prec):
        return _numeric(special.stdtr, *self.args)

    def _latex(self, printer, exp=None):
        out = rf"F_{{{printer._print(self.args[0])}}}\left({printer._print(self.args[1])}\right)"
        return out if exp is None else rf"\left({out}\right)^{{{exp}}}"


class BetaCdf(sp.Function):
    """I_x(a, b) : répartition de la loi bêta."""

    def _eval_is_real(self):
        return True

    def _eval_evalf(self, prec):
        return _numeric(lambda x, a, b: special.betainc(a, b, x), *self.args)

    def _latex(self, printer, exp=None):
        x, a, b = map(printer._print, self.args)
        out = rf"I_{{{x}}}\left({a},\, {b}\right)"
        return out if exp is None else rf"\left({out}\right)^{{{exp}}}"


def _numeric(f, *args):
    values = [a.evalf() for a in args]
    return sp.Float(float(f(*map(float, values)))) if all(v.is_number for v in values) else None


class _Inverse(sp.Function):
    """Réciproque d'une fonction de répartition classique, repérée par la probabilité q de dépasser."""

    def _eval_is_real(self):
        return True

    def _eval_evalf(self, prec):
        return _numeric(self.compute, *self.args)

    def _latex(self, printer, exp=None):
        *p, q = self.args
        out = rf"{self.symbol(printer, *p)}\left({printer._print(sp.simplify(1 - q))}\right)"
        return out if exp is None else rf"\left({out}\right)^{{{exp}}}"


class NormalInv(_Inverse):
    compute = staticmethod(lambda q: -special.ndtri(q))
    symbol = staticmethod(lambda pr: r"\Phi^{-1}")


class StudentInv(_Inverse):
    compute = staticmethod(lambda n, q: stats.t.isf(q, n))
    symbol = staticmethod(lambda pr, n: rf"F_{{{pr._print(n)}}}^{{-1}}")


class GammaInv(_Inverse):
    compute = staticmethod(special.gammainccinv)
    symbol = staticmethod(lambda pr, k: rf"P_{{{pr._print(k)}}}^{{-1}}")


class Chi2Inv(_Inverse):
    compute = staticmethod(lambda d, nc, q: stats.ncx2.isf(q, d, nc))
    symbol = staticmethod(lambda pr, d, nc: rf"F_{{\chi'^{{2}}}}^{{-1}}")


class BetaInv(sp.Function):
    """q tel que I_q(a, b) = p."""

    def _eval_is_real(self):
        return True

    def _eval_evalf(self, prec):
        return _numeric(special.betaincinv, *self.args)

    def _latex(self, printer, exp=None):
        a, b, p = map(printer._print, self.args)
        out = rf"I^{{-1}}\left({p};\, {a},\, {b}\right)"
        return out if exp is None else rf"\left({out}\right)^{{{exp}}}"


def upper(l, q):
    """Seuil dépassé avec probabilité q, ou None sans forme connue."""
    kind, *p = l
    if kind == "normal":
        return p[0] + sp.sqrt(p[1]) * NormalInv(q)
    if kind == "gamma":
        return -p[1] * sp.log(q) if p[0] == 1 else p[1] * GammaInv(p[0], q)
    if kind == "rayleigh":
        return sp.sqrt(-p[0] * sp.log(q))
    if kind in ("ncx2", "rice"):
        k, e, v = p if kind == "ncx2" else (sp.Integer(1), p[0] ** 2, p[1])
        s = v / 2 * Chi2Inv(2 * k, 2 * e / v, q)
        return s if kind == "ncx2" else sp.sqrt(s)
    if kind == "uniform":
        return p[1] - (p[1] - p[0]) * q
    if kind == "lognormal":
        return sp.exp(p[0] + sp.sqrt(p[1]) * NormalInv(q))
    if kind == "weibull":
        return p[1] * (-sp.log(q)) ** (1 / p[0])
    if kind == "nakagami":
        return sp.sqrt(upper(("gamma", p[0], p[1] / p[0]), q))
    if kind in ("student", "k"):
        return None
    if kind == "dbgamma":
        return 10 * Log10(upper(("gamma", *p), q))
    if kind == "order":
        inner, n, k = p
        if k == 1:
            q = 1 - (1 - q) ** (1 / n)
        elif sp.simplify(n - k) == 0:
            q = q ** (1 / n)
        else:
            q = BetaInv(k, n - k + 1, q)
        return upper(inner, q)
    return None


def notes(s):
    """Sens des fonctions utilisées dans un seuil."""
    out = []
    if s.has(GammaInv):
        k = next(iter(s.atoms(GammaInv))).args[0]
        out.append(rf"P_{{{tex(k)}}}(x) = \frac{{\gamma\left({tex(k)},\, x\right)}}{{\Gamma\left({tex(k)}\right)}}")
    if s.has(Chi2Inv):
        d, nc, _ = next(iter(s.atoms(Chi2Inv))).args
        out.append(rf"F_{{\chi'^{{2}}}} : \chi'^{{2}}_{{{tex(d)}}}\left({tex(nc)}\right)")
    if s.has(BetaInv):
        out.append(r"I^{-1} : \text{réciproque de la bêta incomplète}")
    return out


DB = 10 / sp.log(10)


@lru_cache(4096)          # bouger un curseur change les valeurs, pas les formules
def tex(e, exact=False):
    e = sp.simplify(e)
    names = {s: _name(s.name) for s in e.free_symbols}
    return latex(e, names, exact)


GREEK = ("alpha beta gamma delta epsilon zeta eta kappa lambda mu nu xi pi rho sigma tau phi chi psi omega "
         "Gamma Delta Lambda Sigma Phi Psi Omega").split()


def _name(name):
    """sigma_w -> \\sigma_{w}, A1 -> A_{1}, snr -> \\text{snr}."""
    base, index = re.fullmatch(r"([A-Za-z]+)_?(\w*)", name).groups()
    base = "\\" + base if base in GREEK else base if len(base) == 1 else rf"\text{{{base}}}"
    return base + (rf"_{{\text{{{index}}}}}" if index else "")


class LiteralSolver:
    def __init__(self, solver):
        self.solver, self.memo = solver, {}

    # --- loi ---------------------------------------------------------------
    def base(self, node):
        """Loi d'un bloc à conditionner : `law`, ou la bêta, dont seul ce cas s'écrit avec les variables."""
        if node.op == "source" and not node.dim and node.literal and node.literal[0] == "student":          # même sans variance, que `law` compare
            return ("student", *map(to_sympy, node.literal[1]))
        if (found := self.law(node)) or node.op != "source" or node.dim:
            return found
        name, p = node.symbols or getattr(self.solver.law(node), "family", None) or ("", ())
        return ("beta", *(sp.nsimplify(to_sympy(a), rational=True) for a in p)) if name == "beta" else None

    def law(self, node):
        if node not in self.memo:
            try:
                law = self._law(node)
                self.memo[node] = law if law and self._agrees(node, law) else None
            except (NotExact, ValueError):
                self.memo[node] = None
        return self.memo[node]

    def _agrees(self, node, law):
        if law[0] in ("order", "detect", "tail"):
            return True         # construits sur des lois déjà vérifiées
        numeric = self.solver.law(node)
        mean, var = moments(law)
        values = values_of(node)
        mean, var = (complex(sp.N(e.subs(values))) for e in (mean, var))
        std = float(numeric.std)
        scale = max(std, abs(complex(numeric.mean)), 1e-300)
        return abs(mean - complex(numeric.mean)) < 1e-6 * scale and \
            abs(math.sqrt(max(var.real, 0)) - std) < 1e-6 * scale

    def _law(self, node):
        if node.dim:
            return None
        op = node.op
        if op in ("metric", "versus", "compound", "made", "map"):
            return None
        if op == "source":
            return node.literal and (node.literal[0], *map(to_sympy, node.literal[1]))
        if op == "given":
            return self._given(*node.inputs)
        if op == "threshold":
            l, p = self.law(node.inputs[0]), to_sympy(node.literal[1][0])
            s = l and upper(l, p if node.params["side"] == "above" else 1 - p)
            return ("const", s) if s else None
        if op in ("gt", "ge"):
            return self._tail(node)
        if op == "detect":
            laws = [self.law(i) for i in node.inputs]
            return ("detect", *laws, to_sympy(node.literal[1][0])) if all(laws) else None
        if op == "repeat":
            return self._repeat(self.law(node.inputs[0]), node.params["agg"], *map(to_sympy, node.literal[1]))
        if op == "reduce":
            x = node.inputs[0]
            return self._repeat(self.law(x[0]), node.params["agg"], to_sympy(size_of(x)), to_sympy(node.literal[1][0])) \
                if self.solver.iid(x) else None
        if op == "component":
            source = node.inputs[0]
            if source.op == "repeat":
                return self._repeat(self.law(source.inputs[0][node.params["i"]]), source.params["agg"],
                                    *map(to_sympy, source.literal[1]))
            return source.literal and (source.literal[0], *map(to_sympy, source.literal[1]))
        linear = self._linear(node)
        if linear:
            return linear
        laws = [self.law(i) for i in node.inputs]
        if not all(laws):
            return None
        if op == "apply":
            return self._apply(node.params["f"], laws[0])
        if op == "kth" and len(laws) == 1:          # le maximum d'une seule valeur est cette valeur
            return laws[0]
        if op == "sub":
            laws[1] = self._scale(laws[1], sp.Integer(-1))
        elif op == "div":
            if laws[1][0] != "const":
                return None
            laws[1] = ("const", 1 / laws[1][1])
        elif op not in ("add", "mul"):
            return None
        out = laws[0]
        for l in laws[1:]:
            out = out and l and (self._times if op in ("mul", "div") else self._plus)(out, l)
        return out

    def _form(self, n):
        if n.op in ("source", "repeat", "component", "reduce", "given", "threshold"):
            l = self.law(n)
            if l and l[0] == "const":
                return {}, l[1]
            return ({n: sp.Integer(1)}, sp.Integer(0)) if l and l[0] in ("normal", "cn") else None
        if n.op not in ("add", "sub", "mul", "div"):
            return None
        parts = [self._form(i) for i in n.inputs]
        if any(p is None for p in parts):
            return None
        if n.op in ("add", "sub"):
            out, c = dict(parts[0][0]), parts[0][1]
            s = 1 if n.op == "add" else -1
            for t, d in parts[1:]:
                c += s * d
                for k, v in t.items():
                    out[k] = out.get(k, 0) + s * v
            return out, c
        varying, k = None, sp.Integer(1)
        for i, (t, c) in enumerate(parts):
            if t and (varying or n.op == "div" and i):
                return None
            if t:
                varying = t, c
            else:
                k = k / c if n.op == "div" and i else k * c
        t, c = varying or ({}, sp.Integer(1))
        return {a: b * k for a, b in t.items()}, c * k

    def _linear(self, node):
        """Combinaison linéaire de gaussiennes, tirages partagés compris."""
        f = self._form(node)
        if not f:
            return None
        terms, c = f
        if not terms:
            return "const", c
        kinds = {self.law(s)[0] for s in terms}
        if len(kinds) > 1:
            return None
        mean = c + sum(k * self.law(s)[1] for s, k in terms.items())
        var = sp.simplify(sum(k ** 2 * self.law(s)[2] for s, k in terms.items()))
        return ("const", mean) if var == 0 else (kinds.pop(), mean, var)

    def _tail(self, node):
        """x comparé à un nombre s."""
        a, b = (self.law(i) or self._linear(i) for i in node.inputs)
        if not a or not b or (a[0] == "const") == (b[0] == "const"):
            return None
        l, s, above = (a, b[1], 1) if b[0] == "const" else (b, a[1], 0)
        if not cdf(l):
            return None
        value = float(self.solver.law(node.inputs[1 if above else 0]).values[0])
        low = float(self.solver.law(node.inputs[0 if above else 1]).cdf(value))
        inner = l
        while inner[0] == "order":
            inner = inner[1]
        if inner[0] not in ("normal", "dbgamma") and not (value > 0 and 0 < low < 1):
            return None         # hors du support : la formule ne vaut plus
        return "tail", l, s, sp.Integer(above)

    def _given(self, x, cond):
        """x sachant a = b, gaussiens."""
        if cond.op != "eq":
            return None
        fx, fa, fb = self._form(x), *map(self._form, cond.inputs)
        if not (fx and fa and fb):
            return None
        (f, mean), d, gap = fx, dict(fa[0]), fa[1] - fb[1]
        for s, k in fb[0].items():
            d[s] = d.get(s, 0) - k
        laws = {s: self.law(s) for s in {*f, *d}}
        if len({l[0] for l in laws.values()}) != 1:
            return None
        mean += sum(k * laws[s][1] for s, k in f.items())
        gap += sum(k * laws[s][1] for s, k in d.items())
        vx, vd = (sum(k ** 2 * laws[s][2] for s, k in g.items()) for g in (f, d))
        link = sum(k * d[s] * laws[s][2] for s, k in f.items() if s in d)
        if sp.simplify(vd) == 0:
            return None
        kind = next(iter(laws.values()))[0]
        return kind, sp.simplify(mean - link / vd * gap), sp.simplify(vx - link ** 2 / vd)

    @staticmethod
    def _scale(l, a):
        kind, *p = l
        if kind == "const":
            return kind, a * p[0]
        if kind == "circle":
            return kind, sp.Abs(a) * p[0]
        if kind == "noisy":
            return kind, sp.Abs(a) * p[0], a ** 2 * p[1]
        if kind == "gamma" and a.is_positive:
            return kind, p[0], a * p[1]
        if kind == "ncx2" and a.is_positive:
            return kind, p[0], a * p[1], a * p[2]
        if kind in ("rayleigh", "rice") and a.is_positive:
            return (kind, a ** 2 * p[0]) if kind == "rayleigh" else (kind, a * p[0], a ** 2 * p[1])
        if kind == "uniform" and (a.is_positive or a.is_negative):
            return (kind, *(a * v for v in (p if a.is_positive else p[::-1])))
        if kind in ("weibull", "nakagami", "k") and a.is_positive:
            return kind, p[0], a ** (1 if kind == "weibull" else 2) * p[1]
        if kind == "student" and a.is_positive:
            return kind, p[0], a * p[1], a * p[2]
        return None

    def _times(self, a, b):
        if b[0] == "const":
            a, b = b, a
        if a[0] == "const":
            return self._scale(b, a[1])
        if b[0] == "circle":
            a, b = b, a
        if a[0] == "circle" and b[0] == "circle":
            return "circle", a[1] * b[1]
        if a[0] == "circle" and b[0] == "cn" and b[1] == 0:
            return "cn", sp.Integer(0), a[1] ** 2 * b[2]
        return None

    @staticmethod
    def _plus(a, b):
        if b[0] in ("circle", "noisy"):
            a, b = b, a
        if a[0] in ("circle", "noisy") and b[0] == "cn" and b[1] == 0:
            return "noisy", a[1], b[2] + (a[2] if a[0] == "noisy" else 0)
        if a[0] == "const":
            a, b = b, a
        if b[0] == "const" and b[1] == 0:
            return a
        if a[0] == "uniform" and b[0] == "const":
            return "uniform", a[1] + b[1], a[2] + b[1]
        if a[0] == b[0] == "gamma" and sp.simplify(a[2] - b[2]) == 0:
            return "gamma", a[1] + b[1], a[2]
        if a[0] == b[0] == "ncx2" and sp.simplify(a[3] - b[3]) == 0:
            return "ncx2", a[1] + b[1], a[2] + b[2], a[3]
        return None

    @staticmethod
    def _apply(f, l):
        kind, *p = l
        if kind == "order":         # fonction croissante sur le support : le k-ième reste le k-ième
            positive = p[0][0] in ("gamma", "ncx2", "rayleigh", "rice", "lognormal", "weibull", "nakagami")
            if not (f in ("exp", "db") or positive and f in ("square", "abs2", "db20")):
                return None
            inner = LiteralSolver._apply(f, p[0])
            return inner and ("order", inner, *p[1:])
        if f in ("abs", "real") and (kind in ("gamma", "rayleigh", "rice", "ncx2", "weibull", "nakagami", "k", "lognormal") or f == "real" and kind not in ("cn", "circle", "noisy")):
            return l          # déjà positive, ou déjà réelle
        if f == "db20":
            f, l = "db", l if kind == "const" else LiteralSolver._apply("abs2", l)
            if not l:
                return None
            if kind == "const":
                return "const", 20 * Log10(sp.Abs(p[0]))
            kind, *p = l
        if f == "db":
            if kind == "const":
                return "const", 10 * Log10(p[0])
            if kind == "lognormal":
                return "normal", DB * p[0], DB ** 2 * p[1]
            return ("dbgamma", *p) if kind == "gamma" else None
        if kind == "rayleigh" and f in ("square", "abs2"):
            return "gamma", sp.Integer(1), p[0]
        if kind == "nakagami" and f in ("square", "abs2"):
            return "gamma", p[0], p[1] / p[0]
        if kind == "weibull" and f in ("square", "abs2"):
            return "weibull", p[0] / 2, p[1] ** 2
        if kind == "rice" and f in ("square", "abs2"):
            return "ncx2", sp.Integer(1), p[0] ** 2, p[1]
        if kind == "cn":
            mu, v = p
            if f in ("real", "imag"):
                return "normal", getattr(sp, "re" if f == "real" else "im")(mu), v / 2
            if f == "abs2":
                return ("gamma", sp.Integer(1), v) if mu == 0 else ("ncx2", sp.Integer(1), sp.Abs(mu) ** 2, v)
            if f == "abs":
                return ("rayleigh", v) if mu == 0 else ("rice", sp.Abs(mu), v)
        if kind == "circle" and f in ("abs", "abs2"):
            return "const", p[0] if f == "abs" else p[0] ** 2
        if kind == "noisy" and f in ("abs", "abs2"):
            return ("rice", p[0], p[1]) if f == "abs" else ("ncx2", sp.Integer(1), p[0] ** 2, p[1])
        if kind == "normal":
            if f in ("square", "abs2") and p[0] == 0:
                return "gamma", HALF, 2 * p[1]
            if f == "exp":
                return "lognormal", *p
            if f == "real":
                return l
        return None

    def _repeat(self, l, agg, n, k):
        if not l:
            return None
        kind, *p = l
        if agg in ("kth_largest", "kth_smallest"):
            if kind in ("order", "const", "detect", "tail"):
                return None
            return "order", l, n, sp.simplify(k if agg == "kth_largest" else n - k + 1)
        if agg not in ("sum", "mean"):
            return None
        out = {"normal": lambda: (kind, n * p[0], n * p[1]), "cn": lambda: (kind, n * p[0], n * p[1]),
               "gamma": lambda: (kind, n * p[0], p[1]),
               "ncx2": lambda: (kind, n * p[0], n * p[1], p[2])}.get(kind, lambda: None)()
        if out and agg == "mean":
            out = (kind, out[1] / n, out[2] / n ** 2) if kind in ("normal", "cn") else self._scale(out, 1 / n)
        return out


def size_of(x):
    """Nombre de composantes : littéral si une source du vecteur l'est."""
    todo, best = [x], x.dim
    while todo:
        n = todo.pop()
        if n.dim and hasattr(n.size, "names"):
            return n.size
        todo.extend(n.inputs)
    return best


def values_of(node):
    """{symbole: valeur} de tout ce qui est en amont."""
    out, todo, seen = {}, [node], set()
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        todo.extend(n.inputs)
        for a in (*(n.literal or ("", ()))[1], *(n.symbols or ("", ()))[1], n.size):
            for name, v in getattr(a, "names", {}).items():
                out[sp.Symbol(name, positive=True) if v > 0 else sp.Symbol(name, real=True)] = v
    return out


def moments(l):
    """(espérance, variance), exactes."""
    kind, *p = l
    pi = sp.pi
    if kind in ("normal", "cn"):
        return p[0], p[1]
    if kind == "const":
        return p[0], sp.Integer(0)
    if kind == "circle":
        return sp.Integer(0), p[0] ** 2
    if kind == "noisy":
        return sp.Integer(0), p[0] ** 2 + p[1]
    if kind == "gamma":
        return p[0] * p[1], p[0] * p[1] ** 2
    if kind == "dbgamma":
        k, t = p
        return 10 * Log10(t) + DB * sp.digamma(k), DB ** 2 * sp.polygamma(1, k)
    if kind == "ncx2":
        k, e, v = p
        return e + k * v, v * (2 * e + k * v)
    if kind == "rayleigh":
        return sp.sqrt(pi * p[0]) / 2, p[0] * (1 - pi / 4)
    if kind == "rice":
        m, v = p
        x = m ** 2 / (2 * v)
        mean = sp.sqrt(pi * v) / 2 * sp.exp(-x) * ((1 + 2 * x) * sp.besseli(0, x) + 2 * x * sp.besseli(1, x))
        return mean, m ** 2 + v - mean ** 2
    if kind == "lognormal":
        return sp.exp(p[0] + p[1] / 2), (sp.exp(p[1]) - 1) * sp.exp(2 * p[0] + p[1])
    if kind == "weibull":
        mean = p[1] * sp.gamma(1 + 1 / p[0])
        return mean, p[1] ** 2 * sp.gamma(1 + 2 / p[0]) - mean ** 2
    if kind in ("nakagami", "k"):
        mean = sp.sqrt(p[1] / p[0]) * sp.gamma(p[0] + HALF) / sp.gamma(p[0]) * (sp.sqrt(pi) / 2 if kind == "k" else 1)
        return mean, p[1] - mean ** 2
    if kind == "student":
        return p[1], p[2] ** 2 * p[0] / (p[0] - 2)
    a, b = p
    return (a + b) / 2, (b - a) ** 2 / 12


def _symbols(l):
    return set().union(*(_symbols(x) if isinstance(x, tuple) else x.free_symbols for x in l[1:]))


def cdf(l, x="x"):
    """F(x) en LaTeX, ou None sans forme courante."""
    kind, *p = l
    s = sp.Symbol(x, positive=True) if isinstance(x, str) else x
    if kind == "order":
        inner, n, k = p
        c = cdf(inner, x)
        if not c:
            return None
        if k == 1:
            return rf"\left({c}\right)^{{{tex(n)}}}"
        q = tail(inner, x)
        if sp.simplify(n - k) == 0:
            return rf"1-\left({q}\right)^{{{tex(n)}}}"
        return rf"1-I_{{{q}}}\left({tex(k)},\, {tex(n - k + 1)}\right)"
    if kind == "dbgamma" and p[0] == 1 and not isinstance(x, str):
        x = tex(x)
    if kind == "normal":
        return rf"\Phi\left({tex((s - p[0]) / sp.sqrt(p[1]))}\right)"
    if kind == "gamma":
        if p[0] == 1:
            return "1-" + tex(sp.exp(-s / p[1]))
        return rf"\frac{{\gamma\left({tex(p[0])},\, {tex(s / p[1])}\right)}}{{\Gamma\left({tex(p[0])}\right)}}"
    if kind == "dbgamma" and p[0] == 1:
        return rf"1-e^{{-\frac{{10^{{{x}/10}}}}{{{tex(p[1])}}}}}"
    if kind == "rayleigh":
        return "1-" + tex(sp.exp(-s ** 2 / p[0]))
    if kind == "ncx2":
        k, e, v = p
        return rf"1-Q_{{{tex(k)}}}\left({tex(sp.sqrt(2 * e / v))},\, {tex(sp.sqrt(2 * s / v))}\right)"
    if kind == "rice":
        m, v = p
        return rf"1-Q_1\left({tex(sp.sqrt(2 / v) * m)},\, {tex(sp.sqrt(2 / v) * s)}\right)"
    if kind == "uniform":
        return tex((s - p[0]) / (p[1] - p[0]))
    if kind == "weibull":
        return rf"1-e^{{-\left({tex(s / p[1])}\right)^{{{tex(p[0])}}}}}"
    if kind == "lognormal":
        return rf"\Phi\left({tex((sp.log(s) - p[0]) / sp.sqrt(p[1]))}\right)"
    if kind == "nakagami":
        return cdf(("gamma", p[0], p[1] / p[0]), s ** 2)
    if kind == "k":
        z = 2 * sp.sqrt(p[0] / p[1]) * s
        return rf"1-\frac{{2}}{{\Gamma\left({tex(p[0])}\right)}} \left({tex(z / 2)}\right)^{{{tex(p[0])}}} K_{{{tex(p[0])}}}\left({tex(z)}\right)"
    return None


def tail(l, x="x"):
    """1 - F(x) en LaTeX."""
    c = cdf(l, x)
    if not c:
        return None
    if c.startswith("1-"):
        return c[2:]
    return "1-" + (rf"\left({c}\right)" if l[0] == "uniform" else c)


def lines(l):
    kind, *p = l
    if kind == "tail":
        law, s, above = p
        direct = s.is_Symbol or s.is_number and not s.atoms(sp.Function)
        x = s if direct else "s"
        side = f"X > {tex(s) if direct else 's'}" if above else f"X < {tex(s) if direct else 's'}"
        return [f"P({side}) = {tail(law, x) if above else cdf(law, x)}"] + ([] if direct else [f"s = {tex(s)}"] + notes(s))
    if kind == "const":
        return [f"X = {tex(p[0])}"] + notes(p[0])
    x = sp.Symbol("x", positive=True)
    if kind == "normal":
        mu, v = p
        d = sp.Symbol("x", real=True) - mu
        return [rf"X \sim \mathcal{{N}}\left({tex(mu)},\, {tex(v)}\right)",
                rf"f(x) = \frac{{1}}{{{tex(sp.sqrt(2 * sp.pi * v))}}} e^{{-\frac{{{'x' if mu == 0 else rf'{chr(92)}left({tex(d)}{chr(92)}right)'}^{{2}}}}{{{tex(2 * v)}}}}}"]
    if kind == "cn":
        mu, v = p
        z = "|z|^{2}" if mu == 0 else rf"|z-\left({tex(mu)}\right)|^{{2}}"
        return [rf"Z \sim \mathcal{{CN}}\left({tex(mu)},\, {tex(v)}\right)",
                rf"f(z) = \frac{{1}}{{{tex(sp.pi * v)}}} e^{{-\frac{{{z}}}{{{tex(v)}}}}}"]
    if kind == "circle":
        return [rf"Z = {tex(p[0])} \, e^{{i \theta}}"]
    if kind == "noisy":
        return [rf"Z = {tex(p[0])} \, e^{{i \theta}} + W,\; W \sim \mathcal{{CN}}\left(0,\, {tex(p[1])}\right)"]
    if kind == "gamma":
        k, t = p
        if k == 1:
            return [rf"X \sim \text{{Exp}}(\text{{moyenne }} {tex(t)})",
                    rf"f(x) = \frac{{1}}{{{tex(t)}}} {tex(sp.exp(-x / t))},\; x \ge 0"]
        return [rf"X \sim \text{{Gamma}}\left({tex(k)},\, {tex(t)}\right)",
                rf"f(x) = \frac{{x^{{{tex(k - 1)}}} {tex(sp.exp(-x / t))}}}"
                rf"{{\Gamma\left({tex(k)}\right) {tex(t ** k)}}},\; x \ge 0"]
    if kind == "dbgamma":
        k, t = p
        c = cdf(l)
        return [r"X = 10 \log_{10} P,\; P : \text{puissance}", lines(("gamma", k, t))[0].replace("X", "P", 1)] + ([f"F(x) = {c}"] if c else [])
    if kind == "ncx2":
        k, e, v = p
        order = tex(k - 1)
        front = "" if k == 1 else rf"\left(\frac{{x}}{{{tex(e)}}}\right)^{{{tex((k - 1) / 2)}}} "
        return [rf"X \sim \frac{{{tex(v)}}}{{2}} \chi'^{{2}}_{{{tex(2 * k)}}}\left({tex(2 * e / v)}\right)",
                rf"f(x) = \frac{{1}}{{{tex(v)}}} {front}e^{{-\frac{{x+{tex(e)}}}{{{tex(v)}}}}} "
                rf"I_{{{order}}}\left({tex(2 * sp.sqrt(e * x) / v)}\right),\; x \ge 0"]
    if kind == "rayleigh":
        return [rf"X \sim \text{{Rayleigh}},\; E[X^{{2}}] = {tex(p[0])}",
                rf"f(x) = {tex(2 * x / p[0])} {tex(sp.exp(-x ** 2 / p[0]))},\; x \ge 0"]
    if kind == "rice":
        m, v = p
        return [r"X \sim \text{Rice}",
                rf"f(x) = {tex(2 * x / v)} e^{{-\frac{{x^{{2}}+{tex(m ** 2)}}}{{{tex(v)}}}}} "
                rf"I_0\left({tex(2 * m * x / v)}\right),\; x \ge 0"]
    if kind == "weibull":
        return [rf"X \sim \text{{Weibull}}\left({tex(p[0])},\, {tex(p[1])}\right)", f"F(x) = {cdf(l)}"]
    if kind == "nakagami":
        m, w = p
        return [rf"X \sim \text{{Nakagami}}\left({tex(m)},\, {tex(w)}\right)",
                rf"f(x) = {tex(2 * (m / w) ** m / sp.gamma(m) * x ** (2 * m - 1))} \, {tex(sp.exp(-m * x ** 2 / w))},\; x \ge 0"]
    if kind == "student":
        n, m, s = p
        return [rf"X \sim t_{{{tex(n)}}}" if m == 0 and s == 1 else rf"X = {tex(m) + '+' if m != 0 else ''}{_wrapped(tex(s)) + ' ' + chr(92) + ', ' if s != 1 else ''}T,\; T \sim t_{{{tex(n)}}}",
                f"f(x) = {_density(l)}"]
    if kind == "k":
        return [rf"X \sim K\left({tex(p[0])},\, {tex(p[1])}\right)", f"F(x) = {cdf(l)}"]
    if kind == "lognormal":
        return [rf"\ln X \sim \mathcal{{N}}\left({tex(p[0])},\, {tex(p[1])}\right)"]
    if kind == "uniform":
        return [rf"X \sim \mathcal{{U}}\left({tex(p[0])},\, {tex(p[1])}\right)",
                rf"f(x) = \frac{{1}}{{{tex(p[1] - p[0])}}}"]
    if kind == "order":
        inner, n, k = p
        if k == 1:
            first = rf"F(x) = F_X(x)^{{{tex(n)}}}"
        elif sp.simplify(n - k) == 0:
            first = rf"F(x) = 1-\left(1-F_X(x)\right)^{{{tex(n)}}}"
        else:
            first = (rf"F(x) = \sum_{{j=0}}^{{{tex(k - 1)}}} \binom{{{tex(n)}}}{{j}} "
                     rf"\left(1-F_X(x)\right)^{{j}} F_X(x)^{{{tex(n)}-j}}")
        c = cdf(inner)
        return [first] + ([f"F_X(x) = {c}"] if c else [])
    return _detection(*p)


def _detection(h0, h1, pfa):
    a, S = tex(pfa), upper(h0, pfa)
    s = f"s = {tex(S)}" if S is not None else r"s = F_0^{-1}\left(1-" + a + r"\right)"
    if S is not None and h1[0] == "gamma" and h1[1] == 1:
        pd = rf"P_D = e^{{-\frac{{s}}{{{tex(h1[2])}}}}} = {a}^{{{tex(h0[2] / h1[2])}}}" if h0[0] == "gamma" \
            else rf"P_D = e^{{-\frac{{s}}{{{tex(h1[2])}}}}}"
        return [pd, s]
    after = [s] + (notes(S) if S is not None else [f"F_0(x) = {cdf(h0)}"] if cdf(h0) else [])
    t = tail(h1, "s")
    if t:
        return [f"P_D = {t}"] + after
    inner = [x.replace("F_X", "G").replace("F(x)", "F_1(x)") for x in lines(h1)] if h1[0] == "order" else []
    return [r"P_D = 1-F_1(s)"] + after + inner


def expectation(l, value):
    kind, *p = l
    if kind in ("detect", "tail"):
        return rf"E[Y] = P(\text{{vrai}}) \approx {num(value)}" if kind == "tail" else ""
    if kind == "order":
        inner, n, k = p
        if inner[0] == "gamma" and inner[1] == 1:
            body = rf"{tex(inner[2])} \sum_{{j={tex(k)}}}^{{{tex(n)}}} \frac{{1}}{{j}}"
        elif inner[0] == "uniform":
            a, b = inner[1:]
            body = tex(a + (b - a) * (n - k + 1) / (n + 1))
        else:
            return ""
    elif kind == "dbgamma":
        k, t = p
        body = rf"10 \log_{{10}}\left({tex(t)}\right) " + \
            (r"- \frac{10 \gamma}{\ln 10}" if k == 1 else rf"+ \frac{{10}}{{\ln 10}} \psi\left({tex(k)}\right)")
    elif kind == "rice":
        m, v = p
        body = rf"\frac{{{tex(sp.sqrt(sp.pi * v))}}}{{2}} L_{{1/2}}\left({tex(-m ** 2 / v)}\right)"
    else:
        body = tex(moments(l)[0])
    var = "Z" if kind in ("cn", "circle", "noisy") else "X"
    return rf"E[{var}] = {body} \approx {num(value)}"


def _bounds(cond, x, solver, no=False):
    """[(borne basse, borne haute)] de X, écrites avec les variables (None : pas de borne) ; None si la condition n'est pas un intervalle."""
    if cond.op in ("gt", "ge") and x in cond.inputs:
        left = cond.inputs[0] is x
        c = solver.law(cond.inputs[1 if left else 0])
        return ((c[1], None) if left != no else (None, c[1])) if c and c[0] == "const" else None
    if cond.op in ("gt", "ge"):          # la condition porte sur a X + b
        for i, side in enumerate(cond.inputs):
            c, found = solver.law(cond.inputs[1 - i]), terms(side, solver, stop=x)
            if c and c[0] == "const" and found and set(found[0]) == {x}:
                a, b = found[0][x], found[1]
                bound, up = sp.simplify((c[1] - b) / a), float(sp.N(a.subs(values_of(cond)))) > 0
                return (bound, None) if (up == (i == 0)) != no else (None, bound)
    if cond.op == "sub" and (solver.law(cond.inputs[0]) or ("", 0))[1] == 1:
        return _bounds(cond.inputs[1], x, solver, not no)
    if cond.op in ("kth", "mul") and len(cond.inputs) == 2:
        every = cond.op == "mul" or cond.params["k"] == 2
        parts = [_bounds(i, x, solver, no) for i in cond.inputs]
        if every != no and None not in parts:
            low, high = ([p[k] for p in parts if p[k] is not None] for k in (0, 1))
            return (low[0], high[0]) if len(low) == len(high) == 1 else None
    return None


def terms(node, solver, stop=None):
    """({bloc: coefficient}, constante) d'une combinaison linéaire de blocs réels ; None sinon."""
    if node.dim or node.is_complex:
        return None
    if node is stop:
        return {node: sp.Integer(1)}, sp.Integer(0)
    l = solver.law(node)
    if l and l[0] == "const":
        return {}, l[1]
    if node.op not in ("add", "sub", "mul", "div"):
        return {node: sp.Integer(1)}, sp.Integer(0)
    parts = [terms(i, solver, stop) for i in node.inputs]
    if None in parts:
        return None
    if node.op in ("add", "sub"):
        out, c = dict(parts[0][0]), parts[0][1]
        for form, d in parts[1:]:
            sign = 1 if node.op == "add" else -1
            c += sign * d
            for n, k in form.items():
                out[n] = out.get(n, 0) + sign * k
        return {n: k for n, k in out.items() if k != 0}, c
    varying = [i for i, p in enumerate(parts) if p[0]]
    if len(varying) != 1 or node.op == "div" and varying[0]:
        return {node: sp.Integer(1)}, sp.Integer(0)          # un vrai produit : un bloc à part entière
    by = sp.Mul(*(p[1] if node.op == "mul" else 1 / p[1] for i, p in enumerate(parts) if i != varying[0]))
    form, c = parts[varying[0]]
    return {n: k * by for n, k in form.items()}, c * by


def _gap(a, b):
    """« a − b » dans cet ordre, même si b est une somme."""
    return a if b == 0 else f"{a}+{tex(-b)}" if b.is_number and b < 0 else f"{a}-{_wrapped(tex(b))}"


def _below(l, s):
    """P(X < s), les différences écrites dans le bon ordre."""
    kind, *p = l
    if kind == "student":
        return _below(("normal", p[1], p[2] ** 2), s).replace(r"\Phi", rf"F_{{{tex(p[0])}}}")
    if kind == "beta":
        return tex(BetaCdf(s, *p))
    if kind == "uniform" and _symbols(l) | s.free_symbols:
        return rf"\frac{{{_gap(tex(s), p[0])}}}{{{_gap(tex(p[1]), p[0])}}}"
    if kind not in ("normal", "lognormal") or not p[0].free_symbols and not p[1].free_symbols:
        return cdf(l, s)
    gap, d = _gap(tex(s) if kind == "normal" else rf"\ln {_wrapped(tex(s))}", p[0]), sp.sqrt(p[1])
    if s == 0 and kind == "normal" and p[0] != 0:
        gap = tex(-p[0])
    if d != 1 and (1 / d).is_Integer:
        return rf"\Phi\left({tex(1 / d)} \left({gap}\right)\right)"
    return rf"\Phi\left({gap if d == 1 else rf'{chr(92)}frac{{{gap}}}{{{tex(d)}}}'}\right)"


def _above(l, s):
    if l[0] in ("student", "beta"):
        return "1-" + _below(l, s)
    if l[0] == "uniform" and _symbols(l) | s.free_symbols:
        return rf"\frac{{{_gap(tex(l[2]), s)}}}{{{_gap(tex(l[2]), l[1])}}}"
    return "1-" + _below(l, s) if l[0] in ("normal", "lognormal") else tail(l, s)


def _mass(l, low, high, outside=False):
    """P(low < X < high), ou le contraire ; None : pas de borne de ce côté, ou pas de forme connue pour le résultat."""
    if l[0] not in ("student", "beta") and cdf(l) is None or low is None and high is None:
        return None
    if low is not None and high is not None and (l[0] in ("rayleigh", "weibull") or l[0] == "gamma" and l[1] == 1):       # 1 − F est plus court que F
        a, b = tail(l, low), tail(l, high)
        return f"1-{a}+{b}" if outside else f"{a}-{b}"
    if outside:
        return f"1-{_wrapped(_below(l, high))}+{_wrapped(_below(l, low))}"
    return _above(l, low) if high is None else _below(l, high) if low is None else f"{_below(l, high)}-{_wrapped(_below(l, low))}"


def _shared(l, density, c):
    """densité / P(c) ; avec des lettres elle est trop longue pour un bloc : f_ν pour Student, B(a, b) pour la bêta."""
    if not _symbols(l):
        return rf"\frac{{1}}{{P({c})}} \cdot {density}"
    if l[0] == "beta":
        powers = density.split(rf"\Gamma\left({tex(l[2])}\right)}}", 1)[1].strip() or "1"
        return rf"\frac{{{powers}}}{{\text{{B}}\left({tex(l[1])},\, {tex(l[2])}\right) \, P({c})}}"
    n, m, s = l[1:]
    at = _gap("x", m) if s == 1 else rf"\frac{{{_gap('x', m)}}}{{{tex(s)}}}"
    return rf"\frac{{f_{{{tex(n)}}}\left({at}\right)}}{{{'' if s == 1 else _wrapped(tex(s)) + ' ' + chr(92) + ', '}P({c})}}"


def constant(l):
    """Définition de B(a, b), quand `_shared` s'en sert."""
    if l[0] != "beta" or not _symbols(l):
        return []
    a, b = l[1:]
    return [rf"\text{{B}}\left({tex(a)},\, {tex(b)}\right) = \frac{{\Gamma\left({tex(a)}\right) \Gamma\left({tex(b)}\right)}}{{\Gamma\left({tex(a + b)}\right)}}"]


def meaning(l, density=False):
    """Sens de F_ν (Student) et de I_x (bêta), en une ligne ; [] pour les autres lois."""
    if l and l[0] == "student":
        n = tex(l[1])
        return [rf"f_{{{n}}},\, F_{{{n}}} \text{{ : densité et répartition de }} t_{{{n}}}" if density else rf"F_{{{n}}} \text{{ : répartition de }} t_{{{n}}}"]
    if l and l[0] == "beta":
        return [r"I_{x}\left(a,\, b\right) \text{ : répartition de } \text{Beta}\left(a,\, b\right)"]
    return []


def _density(l):
    """f(x) en LaTeX, sans son domaine, ou None."""
    kind, *p = l
    x = sp.Symbol("x", positive=True)
    if kind == "student":
        n, m, s = p
        gap, below = _gap("x", m), "" if s == 1 else _wrapped(tex(s)) + r" \, "
        gap = gap if gap == "x" else rf"\left({gap}\right)"
        front = rf"\frac{{\Gamma\left(\frac{{{tex(n + 1)}}}{{2}}\right)}}{{{below}\sqrt{{{tex(n * sp.pi)}}} \, \Gamma\left(\frac{{{tex(n)}}}{{2}}\right)}}" if n.free_symbols or s.free_symbols \
            else num(float(sp.gamma((n + 1) / 2) / sp.gamma(n / 2) / sp.sqrt(n * sp.pi) / s))
        power = rf"\frac{{{tex(n + 1)}}}{{2}}" if n.free_symbols or not ((n + 1) / 2).is_Integer else tex((n + 1) / 2)
        square = rf"{gap}^{{2}}" if n * s ** 2 == 1 else rf"\frac{{{gap}^{{2}}}}{{{tex(n * s ** 2)}}}"
        return rf"{front} \left(1+{square}\right)^{{-{power}}}"
    if kind == "beta":
        a, b = p
        front = rf"\frac{{\Gamma\left({tex(a + b)}\right)}}{{\Gamma\left({tex(a)}\right) \Gamma\left({tex(b)}\right)}}" if a.free_symbols or b.free_symbols else num(float(sp.gamma(a + b) / sp.gamma(a) / sp.gamma(b)))
        raised = lambda t, e: "" if e == 0 else f" {t}" if e == 1 else rf" {t}^{{{tex(e)}}}"
        return front + raised("x", a - 1) + raised(r"\left(1-x\right)", b - 1)
    if kind == "weibull":
        k, s = p
        power = "" if k == 1 else rf" \left({tex(x / s)}\right)^{{{tex(k - 1)}}}"
        return rf"{tex(k / s)}{power} e^{{-\left({tex(x / s)}\right)^{{{tex(k)}}}}}"
    if kind in ("normal", "lognormal"):
        gap, s = _gap("x" if kind == "normal" else r"\ln x", p[0]), sp.sqrt(p[1])
        gap = gap if gap == "x" else rf"\left({gap}\right)"
        power = rf"{tex(1 / p[1] / 2)} {gap}^{{2}}" if (1 / p[1] / 2).is_Integer else rf"\frac{{{gap}^{{2}}}}{{{tex(2 * p[1])}}}"
        front = (r"x \, " if kind == "lognormal" else "") + ("" if s == 1 else _wrapped(tex(s)) + " ") + r"\sqrt{2\pi}"
        return rf"\frac{{1}}{{{front}}} e^{{-{power}}}"
    found = next((t for t in lines(l) if t.startswith("f(x) = ")), None) if kind in ("normal", "gamma", "uniform", "rayleigh", "rice", "nakagami", "ncx2") else None
    return found and found[7:].split(r",\; ")[0]


def _conditional(node, solver):
    """X sachant une condition, avec les lettres des variables."""
    exact, (x, cond) = solver.solver, node.inputs

    def read(n):
        l = solver.law(n)
        return (tex(l[1]), float(exact.law(n).values[0])) if l and l[0] == "const" else None
    c, long = condition(node, exact, read)
    more = [long] if long else []
    law, base = solver.law(node), solver.base(x)
    if law and law[0] == "const" or law and law[0] == "normal" and law[2] == 0:
        return {"lines": [rf"X \mid {c} \; = {tex(law[1])}"] + more, "expectation": ""} if _symbols(law) else None
    if law:                     # une égalité entre lois normales : la loi obtenue porte un nom
        return {"lines": [t.replace("X", rf"X \mid {c}", 1) if t.startswith("X") else t.replace("(x)", rf"(x \mid {c})", 1) for t in lines(law)] + more,
                "expectation": expectation(law, exact.law(node).mean)} if _symbols(law) else None
    how, region, p = exact.how.get((x, cond), (None, None, None))
    out = exact.law(node)
    if how == "free":           # la condition ne change rien : X garde sa loi
        same = describe_literal(x, solver)
        return same and same | {"lines": same["lines"] + [rf"{'C' if c == 'C' else c} \text{{ sans lien avec }} X"]}
    if c == "C" or p is not None and p >= 1:
        return None
    around = _equals(p) if p is not None else ""
    answer = solver.expected.other(node) if getattr(solver, "expected", None) and how != "region" else None
    chance = [rf"P({c}) = {answer.mass}" + around] if answer and answer.mass else [f"P({c})" + around] if around else []
    chance += answer.extra if answer else []
    if how in ("swap", "through"):
        return {"lines": chance + more, "expectation": ""} if answer and answer.mass else None
    if isinstance(out, Discrete) and (count := Letters(solver, None).count(node)):
        first = rf"X \mid {c} \; = {tex(count.low)}" if count.point else count.law(c, c.replace("X", "x"))
        return {"lines": [first, rf"P({c}) = {count.mass()}" + around] + more, "expectation": ""}
    if isinstance(out, Discrete):
        return {"lines": [rf"P(X=x \mid {c}) = \frac{{P({c} \mid X=x) \, P(X=x)}}{{P({c})}}", *chance] + more, "expectation": ""}
    if how == "weight" and base and _density(base) and (seen := Letters(solver, None).seen(x, cond)):
        return {"lines": [rf"f(x \mid {c}) = {_divided(_density(base), f'P({c})')} \, {seen}", *chance] + more, "expectation": ""}
    if how == "weight":
        return {"lines": [rf"f(x \mid {c}) = \frac{{P({c} \mid X=x) \, f_X(x)}}{{P({c})}}", *chance] + more, "expectation": ""}
    if how != "region":
        return None
    support = exact.law(x)
    where = c.replace("X", "x") if "X" in c and r"\text" not in c.replace(r"\text{ ou }", "").replace(r"\text{ et }", "") else None
    if where is None:
        ends = _bounds(cond, x, solver)
        out = not ends and _bounds(cond, x, solver, no=True)
        if not ends and (not out or None in out):
            return None
        a, b = (e if e is None else tex(e) for e in (ends or out))
        where = rf"x < {a} \text{{ ou }} x > {b}" if out else f"x > {a}" if b is None else f"x < {b}" if a is None else f"{a} < x < {b}"
    bounds = _bounds(cond, x, solver)
    if base and bounds and len(region) == 1:
        low, high = (b if inside else None for b, inside in zip(bounds, (region[0][0] > support.lo, region[0][1] < support.hi)))
        if base[0] == "uniform":
            a, b = low if low is not None else base[1], high if high is not None else base[2]
            return {"lines": [rf"X \mid {c} \sim \mathcal{{U}}\left({tex(a)},\, {tex(b)}\right)", rf"f(x \mid {c}) = \frac{{1}}{{{_gap(tex(b), a) if a.free_symbols else tex(b - a)}}},\; {tex(a)} \le x \le {tex(b)}"] + more, "expectation": ""}
        if base[0] == "gamma" and base[1] == 1 and high is None:
            m = base[2]
            return {"lines": [rf"f(x \mid {c}) = {'' if m == 1 else rf'{chr(92)}frac{{1}}{{{tex(m)}}} '}e^{{-{_gap('x', low) if m == 1 and low == 0 else rf'{chr(92)}left({_gap("x", low)}{chr(92)}right)' if m == 1 else rf'{chr(92)}frac{{{_gap("x", low)}}}{{{tex(m)}}}'}}},\; {where}", rf"P({c}) = {tail(base, low)}" + around] + more, "expectation": ""}
        mass = _mass(base, low, high)
        top = _density(base)
        if mass and top and base[0] in ("student", "beta"):
            return {"lines": [rf"f(x \mid {c}) = {_shared(base, top, c)},\; {where}", rf"P({c}) = {mass}" + around, *meaning(base, density=bool(_symbols(base))), *constant(base)] + more, "expectation": ""}
        if mass and top:
            return {"lines": [rf"f(x \mid {c}) = {_divided(top, _wrapped(mass))},\; {where}", rf"P({c}) = {mass}" + around] + more, "expectation": ""}
    top = _density(base) if base else None
    hole = _bounds(cond, x, solver, no=True) if len(region) == 2 else None          # hors de deux valeurs : le contraire d'« entre »
    if base and top and hole and None not in hole and (mass := _mass(base, *hole, True)):
        if base[0] in ("student", "beta"):
            return {"lines": [rf"f(x \mid {c}) = {_shared(base, top, c)},\; {where}", rf"P({c}) = {mass}" + around, *meaning(base, density=bool(_symbols(base))), *constant(base)] + more, "expectation": ""}
        return {"lines": [rf"f(x \mid {c}) = {_divided(top, _wrapped(mass))},\; {where}", rf"P({c}) = {mass}" + around] + more, "expectation": ""}
    if top is None and not values_of(x):
        top = (density(support) or ("",))[0]
    return {"lines": [rf"f(x \mid {c}) = \frac{{1}}{{P({c})}} \cdot {top or 'f_X(x)'},\; {where}", f"P({c})" + around] + more, "expectation": ""}


class Letters:
    """Ce que « Comment c'est calculé » écrit avec les lettres des variables. Chaque méthode rend None quand aucune lettre n'intervient."""

    def __init__(self, solver, expected):
        self.solver, self.exact, self.expected = solver, solver.solver, expected

    def mean(self, node, law, c):
        """(moyenne de X sachant c, lignes qui l'expliquent)."""
        return self.expected.step(node, law, c)

    def read(self, n):
        """(texte, valeur) d'une entrée constante."""
        l = self.solver.law(n)
        return (tex(l[1]), float(self.exact.law(n).values[0])) if l and l[0] == "const" else None

    def count(self, node):
        """Poisson, binomiale ou géométrique sachant un seuil : voir `counts`."""
        from .counts import counted
        return counted(node, self.solver)

    def sense(self, x, line):
        """Ligne qui explique F_ν ou I_x, quand `line` s'en sert."""
        l = self.solver.base(x)
        return [t for t in meaning(l) if line and t.split(r" \text", 1)[0].split("{x}")[0] in line]

    def mass(self, node):
        """P(condition), quand la condition porte sur un autre bloc."""
        answer = self.expected.other(node)
        return answer and answer.mass

    def rest(self, node):
        """Lignes qui donnent P(condition | X = x)."""
        from .expected import FAILS
        from .others import rest
        try:
            return rest(node, self.solver)
        except FAILS:
            return None

    def param(self, node, k=0):
        e = to_sympy(node.literal[1][k]) if node.literal else None
        return tex(e) if e is not None and e.free_symbols else None

    def size(self, node):
        """Nombre de tirages."""
        e = to_sympy(size_of(node.inputs[0])) if node.op == "reduce" else to_sympy(node.literal[1][0])
        return tex(e) if e.free_symbols else None

    def result(self, node):
        out = describe_literal(node, self.solver)
        return out and out["lines"][0]

    def extra(self, node):
        """Lignes qui définissent les fonctions nommées dans `result`."""
        base = self.solver.base(node.inputs[0])
        return [] if not base or not _symbols(base) else constant(base) if base[0] == "beta" else meaning(base, density=True) if base[0] == "student" else []

    def moments(self, node):
        """(μ, σ²) d'une loi normale, l'un ou l'autre None s'il n'a pas de lettre."""
        l = self.solver.law(node)
        return [tex(e) if e.free_symbols else None for e in l[1:]] if l and l[0] == "normal" else [None, None]

    def gap(self, a, b):
        """(μ, σ²) de A − B, lois normales indépendantes."""
        la, lb = self.solver.law(a), self.solver.law(b)
        if not (la and lb and la[0] == lb[0] == "normal"):
            return [None, None]
        return [tex(e) if e.free_symbols else None for e in (la[1] - lb[1], la[2] + lb[2])]

    def cut(self, x, p, above=True):
        """Le seuil dépassé avec la probabilité p."""
        l = self.solver.law(x)
        s = l and upper(l, p if above else 1 - p)
        return tex(s) if s is not None and s.free_symbols else None

    def threshold(self, node):
        return self.cut(node.inputs[0], to_sympy(node.literal[1][0]), node.params["side"] == "above") if node.literal else None

    def alarm(self, node):
        return self.cut(node.inputs[0], to_sympy(node.literal[1][0])) if node.literal else None

    def undo(self, node, x):
        """(« (y − b)/a », « 1/a ») pour Y = a X + b."""
        def parts(n):
            if n is x:
                return sp.Integer(1), sp.Integer(0)
            l = self.solver.law(n)
            if l and l[0] == "const":
                return sp.Integer(0), l[1]
            (a, b), (c, d) = map(parts, n.inputs)
            return {"add": (a + c, b + d), "sub": (a - c, b - d), "mul": (a * d + b * c, b * d)}[n.op] if n.op != "div" else (a / d, b / d)
        a, b = parts(node)
        if not (a.free_symbols or b.free_symbols):
            return None
        back = _gap("y", b)
        if a == 1:
            return back, ""
        inverse, group = sp.simplify(1 / a), back if back == "y" else rf"\left({back}\right)"
        if a == -1:
            return "-" + group, ""
        size = sp.Abs(a)
        if sp.fraction(sp.together(a))[0] == 1:
            return f"{_wrapped(tex(inverse))} {group}", _wrapped(tex(sp.Abs(inverse))) + r" \, "
        if tex(a).startswith("-") and not a.is_Add:
            return rf"-\frac{{{back}}}{{{tex(-a)}}}", rf"\frac{{1}}{{{tex(size)}}} "
        return rf"\frac{{{back}}}{{{tex(a)}}}", rf"\frac{{1}}{{{tex(size)}}} "

    def area(self, x, event, region, f):
        """« ∫ … dx = … » : la probabilité que x rende `event` vrai."""
        l, law = self.solver.base(x), self.exact.law(x)
        if len(region) == 2 and (hole := _bounds(event, x, self.solver, no=True)) and None not in hole and region[0][0] <= law.lo and region[1][1] >= law.hi:
            parts = [self._piece(l, law, f, *ends) for ends in ((None, hole[0]), (hole[1], None))]
            mass = l and _mass(l, *hole, True)
            return None if None in parts else " + ".join(parts) + (f" = {mass}" if mass else "")
        bounds = _bounds(event, x, self.solver) if len(region) == 1 else None
        if not bounds:
            return None
        low, high = (b if inside else None for b, inside in zip(bounds, (region[0][0] > law.lo, region[0][1] < law.hi)))
        out, mass = self._piece(l, law, f, low, high), l and _mass(l, low, high)
        return out and out + (f" = {mass}" if mass else "")

    @staticmethod
    def _piece(l, law, f, low, high):
        ends = [e for e in (low, high) if e is not None]
        if not any(e.free_symbols for e in ends) and not (l and _symbols(l)):
            return None
        edges = l[1:] if l and l[0] == "uniform" else [sp.Float(v) if v % 1 else sp.Integer(int(v)) if math.isfinite(v) else sp.oo if v > 0 else -sp.oo for v in (law.lo, law.hi)]
        text = lambda e: r"+\infty" if e == sp.oo else r"-\infty" if e == -sp.oo else num(float(e)) if e.is_number else tex(e)
        return rf"\int_{{{text(edges[0] if low is None else low)}}}^{{{text(edges[1] if high is None else high)}}} {f} \, dx"

    def seen(self, x, cond):
        """P(condition | X = x) avec Φ, quand tout le reste de la condition est normal."""
        s = self.solver
        if cond.op not in ("gt", "ge") or s.law(x) is None:
            return None
        own, a, b = s._form(x), *map(s._form, cond.inputs)
        if not (own and a and b) or len(own[0]) != 1:
            return None
        (source, scale), = own[0].items()
        gap = dict(a[0])
        for n, k in b[0].items():
            gap[n] = gap.get(n, 0) - k
        if source not in gap or any(s.law(n)[0] != "normal" for n in gap):
            return None
        slope = sp.simplify(gap.pop(source) / scale)
        middle = a[1] - b[1] - slope * own[1] + sum(k * s.law(n)[1] for n, k in gap.items())
        spread = sp.sqrt(sum(k ** 2 * s.law(n)[2] for n, k in gap.items()))
        if spread == 0 or slope == 0 or not (slope.free_symbols | middle.free_symbols | spread.free_symbols):
            return None
        front = "x" if slope == 1 else "-x" if slope == -1 else _wrapped(tex(slope)) + r" \, x"
        rest = re.sub(r"^- ", "-", tex(middle))
        inside = front if middle == 0 else front + (rest if rest.startswith("-") else "+" + rest)
        return rf"\Phi\left({inside if spread == 1 else rf'{chr(92)}frac{{{inside}}}{{{tex(spread)}}}'}\right)"


def _wrapped(t):
    """Une somme ou une différence entre parenthèses."""
    depth = 0
    for i, ch in enumerate(t):
        depth += (ch in "{(") - (ch in "})")
        if ch in "+-" and not depth and i:
            return rf"\left({t}\right)"
    return t


def describe_literal(node, solver, flipped=False):
    """{"lines", "expectation"} si une variable intervient et que la loi est connue."""
    if not values_of(node):
        return None
    if node.dim:
        if not solver.solver.iid(node):
            return None
        size = to_sympy(size_of(node))
        out = describe_literal(node[0], solver)
        if out is None and size.free_symbols and solver.law(node[0]):       # seul le nombre est littéral
            law = solver.law(node[0])
            out = {"lines": lines(law), "expectation": expectation(law, solver.solver.law(node[0]).mean)}
        return out and out | {"lines": out["lines"] + [independent(tex(size))]}
    if node.op == "given":
        return _conditional(node, solver)
    if node.op == "source" and node.symbols:
        from .counts import plain
        if found := plain(node, solver):
            return {"lines": found, "expectation": ""}
        from .general import source
        if found := source(node, solver):
            return {"lines": found, "expectation": ""}
        if node.symbols[0] == "beta" and (l := solver.base(node)):
            return {"lines": [rf"X \sim \text{{Beta}}\left({tex(l[1])},\, {tex(l[2])}\right)", rf"f(x) = {_density(l)},\; 0 \le x \le 1"], "expectation": ""}
    law, line = solver.law(node), None
    if node.op in ("add", "sub", "mul", "div"):
        def read(n):
            l = solver.law(n)
            return (tex(l[1]), float(solver.solver.law(n).values[0])) if l and l[0] == "const" else None
        line = scaled(node, read)
    if not law and node.op in ("add", "sub", "mul", "div") and not node.is_complex and (found := terms(node, solver)):
        from .uniforms import density_lines
        if pieces := density_lines(*found, solver, values_of(node)):
            return {"lines": pieces, "expectation": ""}
    if not law or not _symbols(law):
        if line and solver.solver.law(node).exact and any(s.name in line[3] for s in values_of(node)):          # la loi reste en chiffres, la relation garde ses lettres
            return {"lines": [f"Y = {line[3]}"], "expectation": f"E[Y] = {line[3].replace('X', 'E[X]')}" + (_equals(solver.solver.law(node).mean) if math.isfinite(solver.solver.law(node).mean) else "")}
        from . import pairs
        if node.op == "kth" and (found := pairs.literal(node, solver)):
            return {"lines": found, "expectation": ""}
        from .general import general
        found = None if law else general(node, solver, flipped)
        return found and {"lines": found, "expectation": ""}
    if line:
        out = [t.replace("f(x)", "f_Y(x)").replace("F(x)", "F_Y(x)") for t in lines(law)]
        return {"lines": [f"Y = {line[3]} {out[0][2:]}" if out[0].startswith(r"X \sim") else f"Y = {line[3]}", *out[not not out[0].startswith(r"X \sim"):]],
                "expectation": expectation(law, solver.solver.law(node).mean).replace("E[X]", "E[Y]", 1)}
    if node.op == "threshold":
        s = solver.solver.law(node).values[0]
        side = ">" if node.params["side"] == "above" else "<"
        return {"lines": [rf"s = {tex(law[1])}"] + notes(law[1]),
                "expectation": rf"P(X {side} s) = {tex(to_sympy(node.literal[1][0]))},\; s \approx {num(s)}"}
    return {"lines": lines(law), "expectation": expectation(law, solver.solver.law(node).mean)}


def solve_formula(node, name, value, target):
    """Valeur de la variable `name` en fonction de l'espérance voulue, ou [] sans forme close."""
    try:
        return _solve_formula(node, name, value, target)
    except (NotImplementedError, NotExact, ValueError, TypeError, ZeroDivisionError, AttributeError):
        return []


def _solve_formula(node, name, value, target):
    solver = LiteralSolver(ExactSolver())
    law, values = solver.law(node), values_of(node)
    v = next((s for s in values if s.name == name), None)
    if not law or v is None:
        return []
    kind = law[0]
    goal = sp.Symbol("P_D" if kind == "detect" else "P_voulue" if kind == "tail" else "E_voulue",
                     **({"positive": True} if target > 0 else {"real": True}))
    if any(s.name == goal.name for s in values):
        return []
    if kind == "detect":
        parts = upper(law[2], goal), upper(law[1], law[3])
    elif kind == "tail":
        parts = upper(law[1], goal if law[3] else 1 - goal), law[2]
    elif kind == "order":
        return []
    else:
        parts = moments(law)[0], goal
    if None in parts:
        return []
    eq = (parts[0] - parts[1]).replace(Log10, lambda a: sp.log(a) / sp.log(10))
    if any(f.has(v) for f in eq.atoms(sp.Function) if not isinstance(f, (sp.log, sp.exp))):
        return []               # la variable est enfermée dans une réciproque sans forme close
    # En dB : on résout en u = 10^(c v), puis on repasse au logarithme.
    powers = [p for p in eq.atoms(sp.Pow) if p.base == 10 and p.exp.has(v)]
    unknown, back = v, lambda e: e
    if powers:
        rates = [sp.simplify(p.exp / v) for p in powers]
        if any(r.has(v) for r in rates):
            return []
        u, c = sp.Dummy("u", positive=True), min(rates, key=lambda r: abs(float(r)))
        eq = eq.subs({p: u ** (r / c) for p, r in zip(powers, rates)})
        unknown, back = u, lambda e: Log10(sp.simplify(e)) / c
    if eq.has(v) and unknown != v:
        return []
    env = {**values, goal: target}
    for root in sp.solve(eq, unknown):
        root = back(root)
        got = complex(sp.N(root.subs(env)))
        if abs(got - value) <= 1e-6 * max(1, abs(value)):
            return [f"{tex(v)} = {tex(root)}"] + notes(root)
    return []
