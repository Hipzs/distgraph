"""Variables aléatoires (graphe d'opérations) et leur calcul.

Un `RV` est un nœud. Réutiliser le même objet, c'est réutiliser le même tirage :
`x + maximum(x, y)` tient compte de la corrélation. `x.fresh()` donne une copie
indépendante de même loi.

Le calcul exact est tenté d'abord ; si aucune méthode ne s'applique
(`NotExact`), on simule.
"""
from __future__ import annotations

from functools import reduce

import numpy as np
from scipy import stats
from scipy.special import bdtr

from .laws import ComplexNormal, ComplexSamples, Continuous, Discrete, Law, Samples

DEFAULT_SAMPLES = 200_000
MAX_PAIRS = 4_000_000     # taille d'une combinaison discrète
MAX_SUPPORT = 50_000
MAX_CASES = 20_000        # cas énumérés pour les tirages partagés
MAX_CDF_COST = 300
MAX_DRAWS = 200_000_000   # tirages élémentaires d'une simulation


class NotExact(Exception):
    """Pas de calcul exact disponible : passer à la simulation."""


class RV:
    __slots__ = ("op", "inputs", "params", "is_complex", "_law")

    def __init__(self, op, inputs=(), **params):
        self.op, self.params, self._law = op, params, None
        self.inputs = tuple(as_rv(i) for i in inputs)
        self.is_complex = _complexity(op, self.inputs, params)

    # --- composition -----------------------------------------------------
    def __add__(self, o): return RV("add", (self, o))
    def __radd__(self, o): return RV("add", (o, self))
    def __sub__(self, o): return RV("sub", (self, o))
    def __rsub__(self, o): return RV("sub", (o, self))
    def __mul__(self, o): return RV("mul", (self, o))
    def __rmul__(self, o): return RV("mul", (o, self))
    def __truediv__(self, o): return RV("div", (self, o))
    def __rtruediv__(self, o): return RV("div", (o, self))
    def __neg__(self): return self * -1
    def __abs__(self): return self.apply("abs")
    def __gt__(self, o): return RV("gt", (self, o))
    def __ge__(self, o): return RV("ge", (self, o))
    def __lt__(self, o): return RV("gt", (o, self))
    def __le__(self, o): return RV("ge", (o, self))

    def eq(self, o):
        """Indicatrice de self == o (`==` reste l'identité Python)."""
        return RV("eq", (self, o))

    def __bool__(self):
        raise TypeError("Une variable aléatoire n'est ni vraie ni fausse ; utilise prob(...).")

    def apply(self, f):
        if f not in FUNCTIONS:
            raise ValueError(f"Fonction inconnue : {f}. Choix : {', '.join(FUNCTIONS)}")
        return RV("apply", (self,), f=f)

    def abs2(self): return self.apply("abs2")
    def real(self): return self.apply("real")
    def imag(self): return self.apply("imag")
    def phase(self): return self.apply("phase")

    def fresh(self):
        """Copie indépendante : tout ce qui est en amont est retiré à nouveau."""
        memo = {}

        def clone(n):
            if id(n) not in memo:
                memo[id(n)] = RV(n.op, [clone(i) for i in n.inputs], **n.params)
            return memo[id(n)]
        return clone(self)

    def repeat(self, n, agg="sum", k=1):
        """Agrège n nouveaux tirages indépendants : sum, mean, max, min,
        kth_largest, kth_smallest, sum_top, sum_bottom."""
        n, k = int(n), int(k)
        if agg not in AGGREGATES:
            raise ValueError(f"Agrégat inconnu : {agg}. Choix : {', '.join(AGGREGATES)}")
        if n < 1:
            raise ValueError("Il faut au moins 1 tirage.")
        if agg in ("max", "min"):
            agg, k = {"max": "kth_largest", "min": "kth_smallest"}[agg], 1
        if agg not in ("sum", "mean") and not 1 <= k <= n:
            raise ValueError(f"Le rang k doit être entre 1 et {n}.")
        return RV("repeat", (self,), n=n, agg=agg, k=k)

    # --- résultats -------------------------------------------------------
    def law(self) -> Law:
        if self._law is None:
            self._law = evaluate([self])[0]
            if isinstance(self._law, Exception):
                err, self._law = self._law, None
                raise err
        return self._law

    @property
    def exact(self): return self.law().exact
    def mean(self): return self.law().mean
    def std(self): return self.law().std
    def cdf(self, x): return self.law().cdf(x)
    def quantile(self, p): return self.law().quantile(p)

    def sample(self, n=1, seed=None):
        """n tirages indépendants (tableau numpy) ; voir aussi sample(n, x, y)."""
        return sample(n, self, seed=seed)[0]

    def __repr__(self):
        return f"<RV {self.op}>"


def _complexity(op, inputs, params):
    """Le résultat est-il complexe ? Refuse ce qui n'a pas de sens sur des complexes."""
    if op == "source":
        return isinstance(params["law"], ComplexNormal)
    first = bool(inputs) and inputs[0].is_complex
    if op == "apply" and first:
        if params["f"] not in COMPLEX_FUNCTIONS:
            raise ValueError("Cette fonction n'est pas disponible sur un complexe : "
                             "prends d'abord le module ou la partie réelle.")
        return params["f"] == "square"
    if op == "apply" or op == "eq":
        return False
    ordered = (op in ("kth", "gt", "ge") and any(i.is_complex for i in inputs)
               or op == "repeat" and first and params["agg"] not in ("sum", "mean"))
    if ordered or op == "where" and first:
        raise ValueError("Les nombres complexes ne sont pas ordonnés : prends d'abord le module "
                         "ou le module carré.")
    return any(i.is_complex for i in inputs)


def as_rv(x):
    return x if isinstance(x, RV) else constant(x)


def constant(value):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("La constante doit être un nombre fini.")
    return RV("source", law=Discrete.point(value), draw=lambda rng, n: np.full(n, value))


def discrete(values, probs=None):
    """Loi discrète quelconque ; `values` peut aussi être un dict {valeur: poids}."""
    if isinstance(values, dict):
        values, probs = list(values), list(values.values())
    values = np.asarray(values, float)
    probs = np.ones(len(values)) if probs is None else np.asarray(probs, float)
    if not len(values) or len(values) != len(probs):
        raise ValueError("Il faut au moins une valeur, et autant de poids que de valeurs.")
    if not np.isfinite(values).all() or not np.isfinite(probs).all():
        raise ValueError("Les valeurs et les poids doivent être finis.")
    if (probs < 0).any() or probs.sum() <= 0:
        raise ValueError("Les poids doivent être positifs, et non tous nuls.")
    law = Discrete(values, probs)
    return RV("source", law=law, draw=lambda rng, n: rng.choice(law.values, n, p=law.probs))


def from_scipy(dist):
    """Toute loi scipy.stats à paramètres fixés, par exemple stats.gamma(2)."""
    if isinstance(getattr(dist, "dist", None), stats.rv_discrete):
        lo, hi = dist.support()
        lo = lo if np.isfinite(lo) else dist.ppf(1e-14)
        hi = hi if np.isfinite(hi) else dist.isf(1e-14)
        if hi - lo > MAX_SUPPORT * 20:
            raise ValueError("Cette loi discrète a trop de valeurs possibles.")
        v = np.arange(lo, hi + 1)
        p = dist.pmf(v)
        keep = p > 1e-18
        law = Discrete(v[keep], p[keep])
    else:
        law = Continuous.from_scipy(dist)
    return RV("source", law=law, draw=lambda rng, n: dist.rvs(size=n, random_state=rng).astype(float))


def normal(mu=0, sigma=1):
    if sigma <= 0:
        raise ValueError("L'écart-type doit être strictement positif.")
    mu, sigma = float(mu), float(sigma)
    return RV("source", law=Continuous.make_normal(mu, sigma),
              draw=lambda rng, n: rng.normal(mu, sigma, n))


def complex_normal(mu=0, var=1):
    """Gaussienne complexe circulaire CN(mu, var) : var = E|z - mu|², soit var/2 sur
    chacune des parties réelle et imaginaire."""
    if not (np.isfinite(var) and np.isfinite(mu) and var > 0):
        raise ValueError("La variance doit être strictement positive, et la moyenne finie.")
    law = ComplexNormal(mu, var)
    return RV("source", law=law, draw=law.draw)


def gamma(shape, scale=1):
    if shape <= 0 or scale <= 0:
        raise ValueError("La forme et l'échelle doivent être strictement positives.")
    return RV("source", law=Continuous.make_gamma(shape, scale),
              draw=lambda rng, n: rng.gamma(shape, scale, n))


def exponential(mean=1):
    return gamma(1, mean)


def _kth(xs, k, largest):
    k = int(k)
    if not 1 <= k <= len(xs):
        raise ValueError(f"Le rang k doit être entre 1 et {len(xs)}.")
    return RV("kth", xs, k=k if largest else len(xs) - k + 1)


def kth_largest(k, *xs): return _kth(xs, k, True)
def kth_smallest(k, *xs): return _kth(xs, k, False)
def maximum(*xs): return _kth(xs, 1, True)
def minimum(*xs): return _kth(xs, 1, False)
def total(*xs): return RV("add", xs)
def product(*xs): return RV("mul", xs)


def where(cond, a, b):
    """a si cond est non nul, sinon b."""
    return RV("where", (cond, a, b))


def mixture(p, a, b):
    """a avec probabilité p, sinon b."""
    if not 0 <= p <= 1:
        raise ValueError("La probabilité doit être entre 0 et 1.")
    return where(discrete([1, 0], [p, 1 - p]), a, b)


def prob(cond):
    """Probabilité d'un événement : prob(x >= 10)."""
    return cond.mean()


# --- opérations élémentaires ----------------------------------------------
FUNCTIONS = {
    "abs": np.abs, "square": np.square, "sqrt": np.sqrt, "exp": np.exp, "log": np.log,
    "abs2": lambda x: np.abs(x) ** 2, "real": np.real, "imag": np.imag, "phase": np.angle,
    "floor": np.floor, "ceil": np.ceil, "round": np.round,
}
COMPLEX_FUNCTIONS = ("abs", "abs2", "real", "imag", "phase", "square")
AGGREGATES = ("sum", "mean", "max", "min", "kth_largest", "kth_smallest", "sum_top", "sum_bottom")
BINARY = {
    "add": np.add, "mul": np.multiply, "sub": np.subtract, "div": np.divide,
    "gt": lambda a, b: (a > b).astype(float),
    "ge": lambda a, b: (a >= b).astype(float),
    # même tolérance que l'arrondi des lois discrètes
    "eq": lambda a, b: (np.abs(a - b) < 1e-9).astype(float),
}


def _safe(f, *args):
    with np.errstate(all="ignore"):
        r = f(*args)
    if not np.isfinite(r).all():
        raise ValueError("Opération impossible sur certaines valeurs "
                         "(division par zéro, log ou racine d'un négatif, dépassement).")
    return r


def _reaches(node, stop):
    """Sources aléatoires atteintes depuis node, sans traverser `stop`, et nœuds vus."""
    seen, todo, out = set(), [node], set()
    while todo:
        n = todo.pop()
        if n in seen or n in stop:
            continue
        seen.add(n)
        if n.op in ("source", "repeat"):
            if not (n.op == "source" and isinstance(n.params["law"], Discrete)
                    and n.params["law"].is_point):
                out.add(n)
        else:
            todo.extend(n.inputs)
    return out, seen


class ExactSolver:
    """Calcule les lois exactement.

    Si deux entrées d'un nœud dépendent d'un même tirage, on énumère les valeurs
    de ce tirage (conditionnement), puis on recombine les cas.
    """

    def __init__(self):
        self.memo, self.failed, self.cases = {}, {}, 0

    def law(self, node, env=None):
        env = env or {}
        if node in env:
            return Discrete.point(env[node])
        _, seen = _reaches(node, ())
        key = (node, frozenset((n, v) for n, v in env.items() if n in seen))
        if key in self.failed:
            raise self.failed[key]
        if key not in self.memo:
            try:
                self.memo[key] = self._solve(node, env)
            except (NotExact, ValueError) as e:
                self.failed[key] = e
                raise
        return self.memo[key]

    def _solve(self, node, env):
        if node.op == "source":
            return node.params["law"]
        if node.op == "repeat":
            return _repeat(self.law(node.inputs[0]), **node.params)
        shared = self._shared(node, env)
        if shared is None:
            return _combine(node, [self.law(i, env) for i in node.inputs])
        pivot = self.law(shared, env)
        if not isinstance(pivot, Discrete):
            raise NotExact
        self.cases += len(pivot.values)
        if self.cases > MAX_CASES:
            raise NotExact
        return _mix([self.law(node, env | {shared: float(v)}) for v in pivot.values], pivot.probs)

    def _shared(self, node, env):
        """Le plus gros sous-calcul commun à deux entrées qui suffit à isoler ses sources."""
        info = [_reaches(i, env) for i in node.inputs]
        count = {}
        for free, _ in info:
            for s in free:
                count[s] = count.get(s, 0) + 1
        dup = {s for s, c in count.items() if c > 1}
        if not dup:
            return None
        best, size = None, 0
        for n in {n for _, seen in info for n in seen}:
            inner, _ = _reaches(n, env)
            if len(inner) <= size or not inner & dup:
                continue
            outer, _ = _reaches(node, {**env, n: 0})
            if not inner & outer:
                best, size = n, len(inner)
        return best


def _mix(laws, weights):
    if all(isinstance(l, Discrete) for l in laws):
        return Discrete(np.concatenate([l.values for l in laws]),
                        np.concatenate([l.probs * w for l, w in zip(laws, weights)]))
    if len(laws) == 1:
        return laws[0]
    if any(isinstance(l, (Discrete, ComplexNormal)) for l in laws):
        raise NotExact    # masses ponctuelles + partie continue, ou mélange complexe
    cost = _cost(sum(l.cost for l in laws))
    return Continuous(lambda x: sum(w * l.F(x) for l, w in zip(laws, weights)),
                      min(l.lo for l in laws), max(l.hi for l in laws), cost=cost)


def _cost(c):
    if c > MAX_CDF_COST:
        raise NotExact
    return c


def _outer(f, a, b):
    if len(a.values) * len(b.values) > MAX_PAIRS:
        raise NotExact
    r = Discrete(_safe(f, a.values[:, None], b.values[None, :]), np.outer(a.probs, b.probs))
    if len(r.values) > MAX_SUPPORT:
        raise NotExact
    return r


def _affine(l, a, b):
    """Loi de a·X + b, X continue."""
    if a == 0:
        return Discrete.point(b)
    if isinstance(l, ComplexNormal):
        return ComplexNormal(a * l.mean + b, a * a * l.var)
    if l.gamma and a > 0 and b == 0:
        return Continuous.make_gamma(l.gamma[0], a * l.gamma[1])
    if l.normal:
        return Continuous.make_normal(a * l.normal[0] + b, abs(a) * l.normal[1])
    F = (lambda x: l.F((x - b) / a)) if a > 0 else (lambda x: 1 - l.F((x - b) / a))
    lo, hi = sorted((a * l.lo + b, a * l.hi + b))
    known = l._mean is not None
    return Continuous(F, lo, hi, mean=a * l._mean + b if known else None,
                      std=abs(a) * l._std if known else None, cost=l.cost)


def _add(a, b):
    if isinstance(a, Discrete) and isinstance(b, Discrete):
        return _outer(np.add, a, b)
    if isinstance(b, Discrete):
        a, b = b, a
    if isinstance(a, Discrete):
        if len(a.values) > MAX_CDF_COST:
            raise NotExact
        return _mix([_affine(b, 1, v) for v in a.values], a.probs)
    if a.normal and b.normal:
        return Continuous.make_normal(a.normal[0] + b.normal[0], np.hypot(a.normal[1], b.normal[1]))
    if isinstance(a, ComplexNormal) and isinstance(b, ComplexNormal):
        return ComplexNormal(a.mean + b.mean, a.var + b.var)
    if a.gamma and b.gamma and np.isclose(a.gamma[1], b.gamma[1], rtol=1e-12):
        return Continuous.make_gamma(a.gamma[0] + b.gamma[0], a.gamma[1])
    raise NotExact


def _mul(a, b):
    if isinstance(a, Discrete) and isinstance(b, Discrete):
        return _outer(np.multiply, a, b)
    if isinstance(b, Discrete):
        a, b = b, a
    if isinstance(a, Discrete) and len(a.values) <= MAX_CDF_COST:
        return _mix([_affine(b, v, 0) for v in a.values], a.probs)
    raise NotExact


def _fold(f, laws):
    # Regrouper d'abord les discrètes entre elles et les normales entre elles.
    groups = [[], [], []]
    for l in laws:
        groups[2 if isinstance(l, Discrete) else 0 if l.normal else 1].append(l)
    parts = [reduce(f, groups[0])] if groups[0] else []
    parts += groups[1]
    parts += [reduce(f, groups[2])] if groups[2] else []
    return reduce(f, parts)


def _compare(op, a, b):
    if isinstance(a, Discrete) and isinstance(b, Discrete):
        return _outer(BINARY[op], a, b)
    if op == "eq":
        return Discrete.point(0)
    if isinstance(b, Discrete):
        p = float(((1 - a.cdf(b.values)) * b.probs).sum())
    elif isinstance(a, Discrete):
        p = float((b.cdf(a.values) * a.probs).sum())
    elif a.normal and b.normal:
        p = 1 - float(_add(a, _affine(b, -1, 0)).cdf(0))
    else:
        raise NotExact
    return Discrete([1, 0], [p, 1 - p])


def _order_cdf(Fs, k):
    """P(k-ième plus grand <= x) = P(au plus k-1 variables dépassent x)."""
    state = [np.ones_like(Fs[0])] + [np.zeros_like(Fs[0]) for _ in range(k - 1)]
    for F in Fs:
        for j in range(k - 1, 0, -1):
            state[j] = state[j] * F + state[j - 1] * (1 - F)
        state[0] = state[0] * F
    return sum(state)


def _from_cdf(values, F):
    return Discrete(values, np.maximum(np.diff(F, prepend=0.0), 0))


def _order(laws, k):
    if all(isinstance(l, Discrete) for l in laws):
        v = np.unique(np.concatenate([l.values for l in laws]))
        if len(v) > MAX_SUPPORT:
            raise NotExact
        return _from_cdf(v, _order_cdf([l.cdf(v) for l in laws], k))
    if len(laws) == 1:
        return laws[0]
    if any(isinstance(l, Discrete) for l in laws):
        raise NotExact
    return Continuous(lambda x: _order_cdf([l.F(x) for l in laws], k),
                      sorted(l.lo for l in laws)[-k], sorted(l.hi for l in laws)[-k],
                      cost=_cost(sum(l.cost for l in laws)))


def _apply_complex(f, l):
    s = np.sqrt(l.var / 2)
    if f in ("real", "imag"):
        return Continuous.make_normal(getattr(l.mean, f), s)
    m = abs(l.mean)
    if f == "abs2":
        return (Continuous.make_gamma(1, l.var) if m == 0
                else Continuous.from_scipy(stats.ncx2(2, (m / s) ** 2, scale=s * s)))
    if f == "abs":
        return Continuous.from_scipy(stats.rayleigh(scale=s) if m == 0 else stats.rice(m / s, scale=s))
    if f == "phase" and m == 0:
        return Continuous.from_scipy(stats.uniform(-np.pi, 2 * np.pi))
    raise NotExact


def _apply(f, l):
    if isinstance(l, Discrete):
        return Discrete(_safe(FUNCTIONS[f], l.values), l.probs)
    if isinstance(l, ComplexNormal):
        return _apply_complex(f, l)
    if f == "real":
        return l
    if f == "imag":
        return Discrete.point(0)
    if f == "abs" and l.lo >= 0:
        return l
    if f == "abs":
        return Continuous(lambda x: np.where(x < 0, 0.0, l.F(x) - l.F(-np.abs(x))),
                          0, max(-l.lo, l.hi), cost=_cost(2 * l.cost))
    if f in ("square", "abs2"):
        if l.normal and l.normal[0] == 0:
            return Continuous.make_gamma(0.5, 2 * l.normal[1] ** 2)

        def F(x):
            r = np.sqrt(np.maximum(x, 0))
            return np.where(x < 0, 0.0, l.F(r) - l.F(-r))
        return Continuous(F, 0, max(l.lo ** 2, l.hi ** 2), cost=_cost(2 * l.cost))

    def edge(g, v):
        with np.errstate(all="ignore"):
            return float(g(v))
    if f == "exp":
        def F(x):
            with np.errstate(all="ignore"):
                return np.where(x > 0, l.F(np.log(np.maximum(x, 1e-300))), 0.0)
        return Continuous(F, edge(np.exp, l.lo), edge(np.exp, l.hi), cost=l.cost)
    if f in ("log", "sqrt"):
        if l.cdf(0) > 0:
            raise ValueError("log et racine demandent une distribution positive.")
        lo = max(l.lo, 0.0)
        if f == "log":
            def F(x):
                with np.errstate(all="ignore"):
                    return l.F(np.exp(x))
            return Continuous(F, edge(np.log, lo), edge(np.log, l.hi), cost=l.cost)
        return Continuous(lambda x: np.where(x < 0, 0.0, l.F(np.square(x))),
                          lo ** 0.5, l.hi ** 0.5, cost=l.cost)
    raise NotExact


def _combine(node, laws):
    op = node.op
    if op == "add":
        return _fold(_add, laws)
    if op == "mul":
        return _fold(_mul, laws)
    if op == "sub":
        a, b = laws
        neg = Discrete(-b.values, b.probs) if isinstance(b, Discrete) else _affine(b, -1, 0)
        return _add(a, neg)
    if op == "div":
        a, b = laws
        if not isinstance(b, Discrete):
            raise NotExact
        if (b.values == 0).any():
            raise ValueError("Division par zéro : le diviseur peut valoir 0.")
        if isinstance(a, Discrete):
            return _outer(np.divide, a, b)
        if len(b.values) > MAX_CDF_COST:
            raise NotExact
        return _mix([_affine(a, 1 / v, 0) for v in b.values], b.probs)
    if op in ("gt", "ge", "eq"):
        return _compare(op, *laws)
    if op == "kth":
        return _order(laws, node.params["k"])
    if op == "apply":
        return _apply(node.params["f"], laws[0])
    if op == "where":
        cond, a, b = laws
        if isinstance(cond, Continuous):
            return a
        p = float(cond.probs[cond.values != 0].sum())
        kept = [(l, w) for l, w in ((a, p), (b, 1 - p)) if w > 0]
        return _mix([l for l, _ in kept], [w for _, w in kept])
    raise NotExact


def _repeat(l, n, agg, k):
    if n == 1:
        return l
    if agg in ("kth_largest", "kth_smallest"):
        k = k if agg == "kth_largest" else n - k + 1
        # Nombre de tirages au-dessus de x : binomiale(n, 1 - F(x)).
        if isinstance(l, Discrete):
            return _from_cdf(l.values, bdtr(k - 1, n, 1 - l.cdf(l.values)))
        return Continuous(lambda x: bdtr(k - 1, n, np.clip(1 - l.F(x), 0, 1)), l.lo, l.hi, cost=l.cost)
    if agg in ("sum", "mean"):
        if not isinstance(l, Discrete):
            if isinstance(l, ComplexNormal):
                out = ComplexNormal(n * l.mean, n * l.var)
            elif l.normal:
                out = Continuous.make_normal(n * l.normal[0], np.sqrt(n) * l.normal[1])
            elif l.gamma:
                out = Continuous.make_gamma(n * l.gamma[0], l.gamma[1])
            else:
                raise NotExact
            return _affine(out, 1 / n, 0) if agg == "mean" else out
        out, power, m = None, l, n
        while m:
            if m & 1:
                out = power if out is None else _outer(np.add, out, power)
            m >>= 1
            if m:
                power = _outer(np.add, power, power)
        return Discrete(out.values / n, out.probs) if agg == "mean" else out
    if not isinstance(l, Discrete):
        raise NotExact
    return _sum_extreme(l, n, k, agg == "sum_top")


def _sum_extreme(l, n, k, top):
    """Somme des k plus grands (ou plus petits) parmi n : on parcourt les valeurs
    dans l'ordre, en comptant combien de tirages tombent sur chacune."""
    if n * n * len(l.values) > 200_000:
        raise NotExact
    order = slice(None, None, -1) if top else slice(None)
    values, probs = l.values[order], l.probs[order]
    rest = np.cumsum(probs[::-1])[::-1]
    states = {(0, 0.0): 1.0}
    for i, (v, p) in enumerate(zip(values, probs)):
        q = 1.0 if i == len(values) - 1 else min(p / rest[i], 1.0)
        pmf = {}
        new = {}
        for (used, s), w in states.items():
            left = n - used
            if left not in pmf:
                pmf[left] = stats.binom.pmf(np.arange(left + 1), left, q)
            for j, pj in enumerate(pmf[left]):
                if pj > 0:
                    key = (used + j, round(s + v * max(min(j, k - used), 0), 10))
                    new[key] = new.get(key, 0.0) + w * pj
        if len(new) > 20_000:
            raise NotExact
        states = new
    return Discrete([s for _, s in states], list(states.values()))


# --- simulation -------------------------------------------------------------
def _draw_cost(node, memo=None):
    memo = {} if memo is None else memo
    if node in memo:
        return 0
    memo[node] = True
    if node.op == "repeat":
        return node.params["n"] * _draw_cost(node.inputs[0])
    return 1 + sum(_draw_cost(i, memo) for i in node.inputs)


class Sampler:
    """Tire des échantillons conjoints : un nœud partagé n'est tiré qu'une fois."""

    def __init__(self, n, seed=None):
        self.n, self.cache = int(n), {}
        self.rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    def sample(self, node):
        if node not in self.cache:
            self.cache[node] = self._draw(node)
        return self.cache[node]

    def _draw(self, node):
        if node.op == "source":
            return node.params["draw"](self.rng, self.n)
        if node.op == "repeat":
            return self._repeat(node)
        xs = [self.sample(i) for i in node.inputs]
        if node.op == "kth":
            k = node.params["k"]
            return np.partition(np.stack(xs), len(xs) - k, axis=0)[len(xs) - k]
        if node.op == "apply":
            return _safe(FUNCTIONS[node.params["f"]], xs[0])
        if node.op == "where":
            return np.where(xs[0] != 0, xs[1], xs[2])
        out = xs[0]
        for x in xs[1:]:
            out = _safe(BINARY[node.op], out, x)
        return out

    def _repeat(self, node):
        n, agg, k = (node.params[p] for p in ("n", "agg", "k"))
        out = np.empty(self.n, complex if node.is_complex else float)
        step = max(1, min(self.n, 2_000_000 // n))
        for i in range(0, self.n, step):
            m = min(step, self.n - i)
            x = Sampler(m * n, self.rng).sample(node.inputs[0]).reshape(m, n)
            if agg == "sum":
                r = x.sum(1)
            elif agg == "mean":
                r = x.mean(1)
            elif agg == "kth_largest":
                r = np.partition(x, n - k, axis=1)[:, n - k]
            elif agg == "kth_smallest":
                r = np.partition(x, k - 1, axis=1)[:, k - 1]
            elif agg == "sum_top":
                r = np.partition(x, n - k, axis=1)[:, n - k:].sum(1)
            else:
                r = np.partition(x, k - 1, axis=1)[:, :k].sum(1)
            out[i:i + m] = r
        return out


def sample(n, *rvs, seed=None):
    """Tirages conjoints : sample(1000, x, y) rend deux tableaux issus des mêmes tirages."""
    n = int(n)
    if n < 1:
        raise ValueError("Il faut au moins 1 point.")
    memo = {}
    if n * sum(_draw_cost(r, memo) for r in rvs) > MAX_DRAWS:
        raise ValueError("Tirage trop lourd : réduis le nombre de points.")
    sampler = Sampler(n, seed)
    return [sampler.sample(r) for r in rvs]


def evaluate(nodes, n_samples=DEFAULT_SAMPLES, seed=0):
    """Loi de chaque nœud, ou l'exception `ValueError` qui l'empêche."""
    solver, samplers, out = ExactSolver(), {}, []
    for node in nodes:
        solver.cases = 0
        try:
            try:
                out.append(solver.law(node))
            except NotExact:
                n = min(n_samples, MAX_DRAWS // max(_draw_cost(node), 1))
                if n < 2_000:
                    raise ValueError("Simulation trop lourde : réduis le nombre de tirages.")
                if n not in samplers:
                    samplers[n] = Sampler(n, seed)
                kind = ComplexSamples if node.is_complex else Samples
                out.append(kind(samplers[n].sample(node)))
        except ValueError as e:
            out.append(e)
    return out
