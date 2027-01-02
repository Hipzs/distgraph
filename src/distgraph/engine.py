"""Variables aléatoires (graphe d'opérations) et leur calcul.

Un `RV` est un nœud. Réutiliser le même objet, c'est réutiliser le même tirage :
`x + maximum(x, y)` tient compte de la corrélation. `x.fresh()` donne une copie
indépendante de même loi.

Le calcul exact est tenté d'abord ; si aucune méthode ne s'applique
(`NotExact`), on simule.
"""
from __future__ import annotations

import math
import operator
from functools import lru_cache, reduce

import numpy as np
from scipy import stats
from scipy.special import bdtr, betainc, expit, logit, ndtr, ndtri

from . import adc, rules, joint, metrics, pivot, versus
from .formulas import describe, expectation
from .laws import (Circle, ComplexLaw, ComplexNormal, ComplexSamples, Continuous, Discrete, IidVector, Law, MixedVector, NoisyCircle, Samples, VectorNormal,
                   VectorSamples)
from .matrices import check_covariance

DEFAULT_SAMPLES = 200_000
MAX_PAIRS = 4_000_000     # taille d'une combinaison discrète
MAX_SUPPORT = 50_000
MAX_CASES = 20_000        # cas énumérés pour les tirages partagés
MAX_CDF_COST = 300
MAX_DRAWS = 200_000_000   # tirages élémentaires d'une simulation
MAX_STORED = 25_000_000   # valeurs gardées en mémoire par une simulation


OPAQUE = ("repeat", "given", "compound", "made")            # de nouveaux tirages : ce qu'il y a derrière ne se voit plus
MAX_STACK = 1024        # éléments d'un vecteur réuni à partir de plusieurs lois
NUMBERS = ("threshold", "versus", "metric")          # un nombre fixe, même si sa valeur vient d'une loi
PARTS = 20                  # séries indépendantes d'une simulation, pour mesurer son erreur


def _number(x):
    """Un résultat tel quel : une loi discrète arrondit ses valeurs, ce qui effacerait une chance sur un milliard."""
    out = Discrete.point(0)
    out.values = np.array([float(x)])
    return out


class NotExact(Exception):
    """Pas de calcul exact disponible : passer à la simulation."""


def _tag(rv, literal, size=None, symbols=None):
    rv.literal, rv.size = literal, size
    if symbols and any(hasattr(a, "names") for a in symbols[1]):
        rv.symbols = symbols
    return rv


class Learnable(NotExact):
    """Pas encore de règle, mais SymPy peut la chercher : `form` = (clé, valeurs), voir rules.py."""

    def __init__(self, form):
        super().__init__()
        self.form = form


def _by_rule(f, a, b):
    if not isinstance(a, Continuous) or not isinstance(b, Continuous):
        raise NotExact
    try:
        return f(a, b)
    except rules.Unknown as e:
        out = _by_integral("add" if f is rules.total else "mul", a, b)
        if out is None:
            raise Learnable(e.form) if e.form else NotExact from None
        out.form = e.form or getattr(a, "form", None) or getattr(b, "form", None)          # SymPy peut encore chercher une densité
        if f is rules.total and (ta := rules.terms_of(a)) and (tb := rules.terms_of(b)):
            out.terms = ta[0] + tb[0], ta[1] + tb[1]
        return out


MAX_REPEAT = 64             # tirages additionnés un à un par doublements
MAX_INTEGRALS = 12          # intégrales enchaînées pour une même loi


def _by_integral(op, a, b):
    """Somme, produit ou quotient de deux lois continues indépendantes, ou None si l'intégrale n'est pas assez précise."""
    deep = max(getattr(a, "deep", 0), getattr(b, "deep", 0)) + 1
    out = pivot.combine(op, a, b) if deep <= MAX_INTEGRALS else None
    if out is None:
        return None
    out.deep = deep
    if op != "div":
        (m, s), (n, t) = (a.mean, a.std), (b.mean, b.std)
        out._mean = m + n if op == "add" else m * n
        out._std = float(np.hypot(s, t)) if op == "add" else float(np.sqrt((s * t) ** 2 + (s * n) ** 2 + (t * m) ** 2))
    return out


class OutOfRange(IndexError, ValueError):
    pass


class RV:
    """Variable aléatoire scalaire (`dim` vaut None) ou vectorielle (`dim` composantes).

    Les opérations s'appliquent composante par composante ; un scalaire combiné à
    un vecteur est le même tirage pour toutes les composantes.
    """

    __slots__ = ("op", "inputs", "params", "is_complex", "dim", "literal", "symbols", "size", "_law", "detail")
    __array_ufunc__ = None      # laisse numpy céder la main à nos opérateurs

    def __init__(self, op, inputs=(), **params):
        self.op, self.params, self._law = op, params, None
        self.detail = None      # (tirages, détail) d'une comparaison de lois, voir versus.py
        self.size = None        # nombre de composantes d'origine, pour les formules littérales
        self.literal = None     # (nom, arguments d'origine), pour les formules littérales
        self.symbols = None     # pareil pour les lois sans formule littérale complète : sert à l'espérance
        self.inputs = tuple(as_rv(i) for i in inputs)
        self.is_complex = _complexity(op, self.inputs, params)
        self.dim = _dimension(op, self.inputs, params)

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

    def db(self, kind="power"):
        """En décibels : 10 log10(x) pour une puissance, 20 log10|x| pour une amplitude."""
        if kind not in ("power", "amplitude"):
            raise ValueError('Décibels : choisis "power" ou "amplitude".')
        return self.apply("db" if kind == "power" else "db20")

    def convert(self, full=1, bits=None):
        """Saturation à ±full, puis quantification sur `bits` bits si on les donne ; voir adc.py."""
        full = float(full)
        if not (math.isfinite(full) and full > 0):
            raise ValueError("La pleine échelle doit être positive.")
        if bits is not None and not (bits == int(bits) and 1 <= bits <= adc.MOST_BITS):
            raise ValueError(f"Nombre de bits : un entier de 1 à {adc.MOST_BITS}.")
        return RV("convert", (self,), full=full, bits=None if bits is None else int(bits))

    def abs2(self): return self.apply("abs2")
    def real(self): return self.apply("real")
    def imag(self): return self.apply("imag")
    def phase(self): return self.apply("phase")

    def fresh(self):
        """Copie indépendante : tout ce qui est en amont est retiré à nouveau."""
        memo = {}

        def clone(n):
            if id(n) not in memo:
                memo[id(n)] = _tag(RV(n.op, [clone(i) for i in n.inputs], **n.params), n.literal, n.size, n.symbols)
            return memo[id(n)]
        return clone(self)

    def repeat(self, n, agg="sum", k=1):
        """Agrège n nouveaux tirages indépendants : sum, mean, max, min,
        kth_largest, kth_smallest, sum_top, sum_bottom."""
        names = "repeat", (n, 1 if agg in ("max", "min") else k)
        n = int(n)
        if n < 1:
            raise ValueError("Il faut au moins 1 tirage.")
        agg, k = _aggregate_args(agg, k, n)
        return _tag(RV("repeat", (self,), n=n, agg=agg, k=k), names)

    # --- vecteurs --------------------------------------------------------
    def vector(self, n):
        """Vecteur de n composantes indépendantes, toutes de cette loi : exponential(2).vector(64)."""
        if self.op != "source" or self.dim:
            raise ValueError("vector(n) s'applique à une loi de départ, comme normal() ou exponential().")
        size, n = n, int(n)
        if n < 1:
            raise ValueError("Il faut au moins 1 élément.")
        law, one = self.params["law"], self.params["draw"]
        if isinstance(law, ComplexNormal):      # reste gaussien : combinaisons linéaires exactes
            law = VectorNormal(np.full(n, law.mean), law.var * np.eye(n), True)
        elif getattr(law, "normal", None):
            law = VectorNormal(np.full(n, law.normal[0]), law.normal[1] ** 2 * np.eye(n), False)
        else:
            law = IidVector(law, n)
        return _tag(RV("source", law=law, draw=lambda rng, m: one(rng, (m, n))), self.literal, size, self.symbols)

    def __len__(self):
        if self.dim is None:
            raise TypeError("Cette variable est un nombre, pas un vecteur.")
        return self.dim

    def __getitem__(self, i):
        """Composante i, numérotée à partir de 0."""
        n = len(self)
        i = operator.index(i)
        if not -n <= i < n:
            raise OutOfRange(f"Le vecteur n'a que {n} éléments.")
        return _component(self, i % n, {})

    def reduce(self, agg="sum", k=1):
        """Résume les composantes du vecteur ; mêmes agrégats que repeat."""
        if self.dim is None:
            raise ValueError("Il faut un vecteur en entrée.")
        names = "reduce", (1 if agg in ("max", "min") else k,)
        agg, k = _aggregate_args(agg, k, self.dim)
        if self.op == "stack" and not (self.is_complex and agg not in ("sum", "mean")):
            # Mêmes calculs que les blocs « Somme » et « Statistique d'ordre » sur les lois réunies, exacts plus souvent.
            if agg in ("sum", "mean"):
                out = total(*(i.reduce("sum") if i.dim else i for i in self.inputs))
                return out if agg == "sum" else out * (1 / self.dim)
            if agg in ("kth_largest", "kth_smallest"):
                return (kth_largest if agg == "kth_largest" else kth_smallest)(k, *(self[i] for i in range(self.dim)))
        return _tag(RV("reduce", (self,), agg=agg, k=k), names)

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
    def formula(self):
        """Formule analytique (lignes LaTeX), ou None si le résultat est simulé."""
        solver = ExactSolver()
        try:
            return describe(self, solver)
        except NotExact:
            return None

    def literal_formula(self):
        """Formule en fonction des `variable(...)` utilisées (lignes LaTeX), ou None."""
        from .literal import LiteralSolver, describe_literal
        out = describe_literal(self, LiteralSolver(ExactSolver()))
        return out and out["lines"] + [out["expectation"]] * bool(out["expectation"])

    def derivation(self):
        """Calcul développé par SymPy : [{"title", "text", "lines"}]. Lève ValueError sans forme simple."""
        from .derivation import derive
        return derive(self)["steps"]

    def mean_formula(self):
        """Espérance en LaTeX (formule et valeur), ou None si le résultat est simulé."""
        solver = ExactSolver()
        try:
            return expectation(self, solver)
        except NotExact:
            return None

    def cdf(self, x): return self.law().cdf(x)
    def quantile(self, p): return self.law().quantile(p)

    def sample(self, n=1, seed=None):
        """n tirages indépendants (tableau numpy) ; voir aussi sample(n, x, y)."""
        return sample(n, self, seed=seed)[0]

    def __repr__(self):
        return f"<RV {self.op}>"


def _aggregate_args(agg, k, n):
    if agg not in AGGREGATES:
        raise ValueError(f"Agrégat inconnu : {agg}. Choix : {', '.join(AGGREGATES)}")
    if agg in ("max", "min"):
        return {"max": "kth_largest", "min": "kth_smallest"}[agg], 1
    k = int(k)
    if agg not in ("sum", "mean") and not 1 <= k <= n:
        raise ValueError(f"Le rang k doit être entre 1 et {n}.")
    return agg, k


def _dimension(op, inputs, params):
    if op == "source":
        return getattr(params["law"], "dim", None)
    if op in ("component", "reduce"):
        return None
    if op == "stack":
        return sum(i.dim or 1 for i in inputs)
    if op == "made":
        if any(i.dim or i.is_complex for i in inputs):
            raise ValueError("Ce bloc demande des nombres réels : prends un élément du vecteur, ou le module.")
        return params["spec"].dim
    if op == "threshold" and inputs[0].dim:
        raise ValueError("Le seuil porte sur un nombre : résume d'abord le vecteur, ou prends un élément.")
    if op in ("metric", "compound") and any(i.dim for i in inputs):
        raise ValueError("Ce bloc porte sur des nombres : résume d'abord le vecteur, ou prends un élément.")
    if op == "detect" and any(i.dim for i in inputs):
        raise ValueError("Le test compare deux nombres : résume d'abord chaque vecteur.")
    if op == "versus" and any(i.dim for i in inputs):
        raise ValueError("La comparaison porte sur deux nombres : prends un élément de chaque vecteur, ou résume-les.")
    dims = {i.dim for i in inputs} - {None}
    if len(dims) > 1:
        raise ValueError(f"Vecteurs de tailles différentes : {' et '.join(map(str, sorted(dims)))}.")
    return dims.pop() if dims else None


def _component(x, i, memo):
    """Descend jusqu'aux sources : (a + b)[i] devient a[i] + b[i], ce qui garde
    accessibles les formules exactes de chaque composante."""
    if x.dim is None:
        return x
    if x.op == "stack":         # le numéro change d'une entrée à l'autre : pas de mémoire commune
        for n in x.inputs:
            if i < (n.dim or 1):
                return _component(n, i, {})
            i -= n.dim or 1
    if x not in memo:
        if x.op in ("source", "repeat", "made"):
            memo[x] = RV("component", (x,), i=i)
        else:
            memo[x] = RV(x.op, [_component(n, i, memo) for n in x.inputs], **x.params)
    return memo[x]


def _complexity(op, inputs, params):
    """Le résultat est-il complexe ? Refuse ce qui n'a pas de sens sur des complexes."""
    if op == "source":
        return getattr(params["law"], "is_complex", False)
    first = bool(inputs) and inputs[0].is_complex
    if op == "apply" and first:
        if params["f"] == "db":
            raise ValueError("Un complexe n'est pas une puissance : choisis « Amplitude », ou prends d'abord le module carré.")
        if params["f"] not in COMPLEX_FUNCTIONS:
            raise ValueError("Cette fonction n'est pas disponible sur un complexe : "
                             "prends d'abord le module ou la partie réelle.")
        return params["f"] == "square"
    if op in ("apply", "eq", "made"):
        return False
    if op == "map" and first:
        raise ValueError("Cette fonction porte sur un nombre réel : prends d'abord le module, ou une des deux parties.")
    if op == "metric" and any(i.is_complex for i in inputs):
        raise ValueError("Ce bloc porte sur des nombres réels : prends d'abord le module, ou une des deux parties.")
    if op == "versus":
        if params["kind"] != "joint" and inputs[0].is_complex != inputs[1].is_complex:
            raise ValueError("Compare deux valeurs réelles, ou deux complexes : prends d'abord le module ou la partie réelle du complexe.")
        return False
    if op == "given":
        if inputs[1].is_complex:
            raise ValueError("La condition doit valoir 0 ou 1 : utilise « Comparer A et B ».")
        return first
    ordered = (op in ("kth", "gt", "ge", "detect", "threshold") and any(i.is_complex for i in inputs)
               or op in ("repeat", "reduce") and first and params["agg"] not in ("sum", "mean"))
    if ordered or op == "where" and first:
        raise ValueError("Les nombres complexes ne sont pas ordonnés : prends d'abord le module "
                         "ou le module carré.")
    return any(i.is_complex for i in inputs)


def as_rv(x):
    return x if isinstance(x, RV) else constant(x)


def constant(value):
    raw, value = value, float(value)
    if not np.isfinite(value):
        raise ValueError("La constante doit être un nombre fini.")
    return _tag(RV("source", law=Discrete.point(value), draw=lambda rng, n: np.full(n, value)),
                ("const", (raw,)))


def discrete(values, probs=None):
    """Loi discrète quelconque ; `values` peut aussi être un dict {valeur: poids}."""
    if isinstance(values, dict):
        values, probs = list(values), list(values.values())
    values = list(values)
    symbols = "discrete", (*values, *([1] * len(values) if probs is None else probs))
    values = np.asarray(values, float)
    probs = np.ones(len(values)) if probs is None else np.asarray(probs, float)
    if not len(values) or len(values) != len(probs):
        raise ValueError("Il faut au moins une valeur, et autant de poids que de valeurs.")
    if not np.isfinite(values).all() or not np.isfinite(probs).all():
        raise ValueError("Les valeurs et les poids doivent être finis.")
    if (probs < 0).any() or probs.sum() <= 0:
        raise ValueError("Les poids doivent être positifs, et non tous nuls.")
    law = Discrete(values, probs)
    return _tag(RV("source", law=law, draw=lambda rng, n: rng.choice(law.values, n, p=law.probs)), None, symbols=symbols if len(values) <= 12 else None)


def die(sides=6):
    """Dé équilibré à `sides` faces."""
    return _tag(discrete(range(1, sides + 1)), None, symbols=("die", (sides,)))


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
        if (dist.dist.name, len(dist.args)) in (("binom", 2), ("poisson", 1), ("geom", 1), ("hypergeom", 3)) and not dist.kwds:
            law.family, law.whole = (dist.dist.name, dist.args), dist          # la loi entière, pour les chances sous 10⁻¹⁴
    else:
        law = Continuous.from_scipy(dist)
    known = getattr(dist, "dist", None) is not None and not dist.kwds and (dist.dist.name, len(dist.args)) in (("binom", 2), ("poisson", 1), ("geom", 1), ("hypergeom", 3), ("beta", 2))
    return _tag(RV("source", law=law, draw=lambda rng, n: dist.rvs(size=n, random_state=rng).astype(float)), None, symbols=(dist.dist.name, dist.args) if known else None)


def normal(mu=0, sigma=1):
    if sigma <= 0:
        raise ValueError("L'écart-type doit être strictement positif.")
    names = "normal", (mu, sigma ** 2)
    mu, sigma = float(mu), float(sigma)
    return _tag(RV("source", law=Continuous.make_normal(mu, sigma),
                   draw=lambda rng, n: rng.normal(mu, sigma, n)), names)


def uniform(a=0, b=1):
    if not a < b:
        raise ValueError("Le minimum doit être inférieur au maximum.")
    return _tag(from_scipy(stats.uniform(float(a), float(b) - float(a))), ("uniform", (a, b)))


def complex_normal(mu=0, var=1, im=0):
    """Gaussienne complexe circulaire CN(mu, var) : var = E|z - mu|², soit var/2 sur
    chacune des parties réelle et imaginaire. `im` s'ajoute à la partie imaginaire de mu."""
    symbols = ("cn", (mu, im, var)) if im != 0 and not isinstance(mu, complex) else None
    mu = complex(mu) + 1j * float(im) if im != 0 else mu
    if not (np.isfinite(var) and np.isfinite(mu) and var > 0):
        raise ValueError("La variance doit être strictement positive, et la moyenne finie.")
    law = ComplexNormal(mu, var)
    return _tag(RV("source", law=law, draw=law.draw), None if isinstance(mu, complex) else ("cn", (mu, var)), symbols=symbols)


def constant_modulus(radius=1, phases=None, dim=None):
    """Complexe de module fixe et de phase aléatoire : radius·exp(iθ).

    θ est uniforme sur le cercle, ou tiré parmi `phases` angles 2πk/phases
    (2 : BPSK, 4 : QPSK…). `dim` donne un vecteur de composantes indépendantes.
    """
    if not (np.isfinite(radius) and radius > 0):
        raise ValueError("Le module doit être strictement positif.")
    if phases is not None and (phases != int(phases) or phases < 2):
        raise ValueError("Il faut au moins 2 phases.")
    law = Circle(radius, phases and int(phases))
    z = _tag(RV("source", law=law, draw=law.draw), ("circle", (radius,)))
    return z if dim is None else z.vector(dim)


def _vector(mean, cov, is_complex):
    cov, root = check_covariance(cov, is_complex)
    mean = np.asarray(mean)
    if mean.ndim > 1 or mean.ndim == 1 and len(mean) != len(cov):
        raise ValueError(f"La moyenne doit être un nombre, ou {len(cov)} nombres comme la covariance.")
    if np.iscomplexobj(mean) and not is_complex:
        if mean.imag.any():
            raise ValueError("Une moyenne complexe demande un vecteur complexe.")
        mean = mean.real
    mean = np.broadcast_to(mean, len(cov)).astype(complex if is_complex else float)
    if not np.isfinite(mean).all():
        raise ValueError("La moyenne doit être finie.")
    law = VectorNormal(mean, cov, is_complex, root)
    return RV("source", law=law, draw=law.draw)


def normal_vector(mean, cov):
    """Vecteur gaussien réel de covariance `cov` ; `mean` : un nombre ou un vecteur."""
    return _vector(mean, cov, False)


def complex_normal_vector(mean, cov):
    """Vecteur gaussien complexe circulaire, avec cov = E[(z - mean)(z - mean)ᴴ]."""
    return _vector(mean, cov, True)


def gamma(shape, scale=1):
    if shape <= 0 or scale <= 0:
        raise ValueError("La forme et l'échelle doivent être strictement positives.")
    names = "gamma", (shape, scale)
    shape, scale = float(shape), float(scale)
    return _tag(RV("source", law=Continuous.make_gamma(shape, scale),
                   draw=lambda rng, n: rng.gamma(shape, scale, n)), names)


def _classic(name, params, F, lo, mean, std, draw, S=None):
    """Loi continue classique : `params` garde les expressions des variables, `F` est sa répartition."""
    mean, std = (float(v) if np.isfinite(v) else np.nan for v in (mean, std))      # nan : infinie
    law = Continuous(F, lo, np.inf, mean=mean, std=std, family=(name, tuple(map(float, params))), S=S)
    return _tag(RV("source", law=law, draw=draw), (name, params))


def _positive(**values):
    for name, v in values.items():
        if v <= 0:
            raise ValueError(f"{name.replace('_', ' ')} : un nombre strictement positif est attendu.")


def rayleigh(power=1):
    """Module d'une gaussienne complexe centrée ; `power` = E[X²]."""
    _positive(Puissance=power)
    v = float(power)
    return _classic("rayleigh", (power,), lambda x: -np.expm1(-np.maximum(x, 0) ** 2 / v), 0, np.sqrt(np.pi * v) / 2, np.sqrt(v * (1 - np.pi / 4)),
                    lambda rng, n: np.sqrt(rng.exponential(v, n)), lambda x: np.exp(-np.maximum(x, 0) ** 2 / v))


def rice(amplitude=1, var=1):
    """Module d'une amplitude fixe noyée dans un bruit gaussien complexe de variance `var`."""
    _positive(Amplitude=amplitude, Variance=var)
    m, v = float(amplitude), float(var)
    s = np.sqrt(v / 2)
    d = stats.rice(m / s, scale=s)
    return _classic("rice", (amplitude, var), d.cdf, 0, d.mean(), d.std(), lambda rng, n: np.hypot(rng.normal(m, s, n), rng.normal(0, s, n)), d.sf)


def nakagami(shape=1, power=1):
    """Racine d'une gamma ; `power` = E[X²]. Forme 1 : Rayleigh."""
    from scipy.special import gammainc, gammaincc, poch
    _positive(Forme=shape, Puissance=power)
    m, w = float(shape), float(power)
    mean = poch(m, .5) * np.sqrt(w / m)
    return _classic("nakagami", (shape, power), lambda x: gammainc(m, m * np.maximum(x, 0) ** 2 / w), 0, mean, np.sqrt(w - mean ** 2),
                    lambda rng, n: np.sqrt(rng.gamma(m, w / m, n)), lambda x: gammaincc(m, m * np.maximum(x, 0) ** 2 / w))


def weibull(shape=1, scale=1):
    from scipy.special import gamma as G
    _positive(Forme=shape, Échelle=scale)
    k, s = float(shape), float(scale)
    mean = s * G(1 + 1 / k)
    return _classic("weibull", (shape, scale), lambda x: -np.expm1(-(np.maximum(x, 0) / s) ** k), 0, mean, np.sqrt(s * s * G(1 + 2 / k) - mean ** 2),
                    lambda rng, n: s * rng.weibull(k, n), lambda x: np.exp(-(np.maximum(x, 0) / s) ** k))


def student(df=5, loc=0, scale=1):
    """Queues épaisses. Moyenne infinie jusqu'à 1 degré de liberté, variance infinie jusqu'à 2."""
    from scipy.special import stdtr
    _positive(Degrés_de_liberté=df, Échelle=scale)
    n_, m, s = float(df), float(loc), float(scale)
    return _classic("student", (df, loc, scale), lambda x: stdtr(n_, (np.asarray(x, float) - m) / s), -np.inf,
                    m if n_ > 1 else np.inf, s * np.sqrt(n_ / (n_ - 2)) if n_ > 2 else np.inf,
                    lambda rng, n: m + s * rng.standard_t(n_, n), lambda x: stdtr(n_, (m - np.asarray(x, float)) / s))


def k_law(shape=1, power=1):
    """Module d'un bruit gaussien complexe dont la puissance fluctue selon une gamma : fouillis radar."""
    from scipy.special import gammaln, kve, poch
    _positive(Forme=shape, Puissance=power)
    v, w = float(shape), float(power)
    if v > 50:
        raise ValueError("Loi K : forme de 50 au plus. Au-delà, elle se confond avec une loi de Rayleigh.")

    def F(x):
        z = 2 * np.sqrt(v / w) * np.maximum(np.asarray(x, float), 0)
        with np.errstate(all="ignore"):
            q = 2 * np.exp(v * np.log(z / 2) - gammaln(v) - z) * kve(v, z)
        return np.where(z < 1e-150, 0.0, 1 - np.where(np.isfinite(q), q, 1.0))
    mean = np.sqrt(np.pi * w / v) / 2 * poch(v, .5)
    return _classic("k", (shape, power), F, 0, mean, np.sqrt(w - mean ** 2),
                    lambda rng, n: np.sqrt(rng.gamma(v, w / v, n) * rng.exponential(1, n)))


def extreme_law(loc=0, scale=1, shape=0):
    """Loi des valeurs extrêmes (GEV) : le maximum d'un grand nombre de tirages. Forme 0 : Gumbel ; positive : queue lourde."""
    from scipy.special import gamma as G
    _positive(Échelle=scale)
    symbols = "gumbel" if abs(float(shape)) < 1e-9 else "gev", (loc, scale, shape)
    m, s, k = float(loc), float(scale), float(shape)
    if not -1 <= k <= 2:
        raise ValueError("Forme : un nombre entre -1 et 2.")
    if abs(k) < 1e-9:
        F, Q = (lambda x: np.exp(-np.exp(np.minimum(-(x - m) / s, 700)))), (lambda u: m - s * np.log(-np.log(u)))
        mean, std, lo, hi = m + s * np.euler_gamma, s * np.pi / np.sqrt(6), -np.inf, np.inf
    else:
        def F(x):
            t = np.maximum(1 + k * (np.asarray(x, float) - m) / s, 0)
            with np.errstate(all="ignore"):
                return np.exp(-t ** (-1 / k))
        Q = lambda u: m + s * ((-np.log(u)) ** -k - 1) / k
        mean = m + s * (G(1 - k) - 1) / k if k < 1 else np.inf
        std = s / abs(k) * np.sqrt(max(G(1 - 2 * k) - G(1 - k) ** 2, 0)) if k < .5 else np.inf
        lo, hi = (m - s / k, np.inf) if k > 0 else (-np.inf, m - s / k)
    return _tag(_shaped(F, Q, lo, hi, mean, std, ("gev", (m, s, k))), None, symbols=symbols)


def _shaped(F, Q, lo, hi, mean=None, std=None, family=None):
    """Source continue tirée par ses quantiles Q."""
    known = [None if v is None else float(v) if np.isfinite(v) else np.nan for v in (mean, std)]
    law = Continuous(F, lo, hi, mean=known[0], std=known[1], family=family) if F else Continuous.from_quantile(Q, lo, hi, family=family)
    return RV("source", law=law, draw=lambda rng, n: Q(np.clip(rng.random(n), 1e-300, 1 - 1e-16)))


def expert_law(low, mode, high, kind="pert"):
    """Loi tirée de trois avis : pessimiste, probable, optimiste.

    "pert" et "triangle" : `low` et `high` sont les bornes, `mode` la valeur la plus probable ;
    "quantiles" : une fois sur dix en dessous de `low`, une fois sur deux de `mode`, neuf fois sur dix de `high`.
    """
    symbols = kind, (low, mode, high)
    a, m, b = float(low), float(mode), float(high)
    if not (a <= m <= b and a < b):
        raise ValueError("Range les trois valeurs dans l'ordre : la plus petite, la probable, la plus grande.")
    if kind == "triangle":
        c = (m - a) / (b - a)

        def F(x):
            u = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
            return np.where(u < c, u * u / c if c else 0, 1 - (1 - u) ** 2 / (1 - c) if c < 1 else u * u)
        Q = lambda u: a + (b - a) * np.where(u < c, np.sqrt(u * c), 1 - np.sqrt((1 - u) * (1 - c)))
        return _tag(_shaped(F, Q, a, b, (a + m + b) / 3, np.sqrt((a * a + m * m + b * b - a * m - a * b - m * b) / 18), ("triangle", (a, m, b))), None, symbols=symbols)
    if kind == "pert":
        p, q = 1 + 4 * (m - a) / (b - a), 1 + 4 * (b - m) / (b - a)
        d = stats.beta(p, q, a, b - a)
        return _tag(RV("source", law=Continuous.from_scipy(d, ("pert", (a, m, b))), draw=lambda rng, n: a + (b - a) * rng.beta(p, q, n)), None, symbols=symbols)
    if kind != "quantiles":
        raise ValueError('Avis : choisis "pert", "triangle" ou "quantiles".')
    if not a < m < b:
        raise ValueError("Avec des quantiles, les trois valeurs doivent être différentes.")
    # Loi « metalog » à trois termes : elle passe exactement par les trois quantiles.
    r = (m - a) / (b - a)
    if not .15 < r < .85:
        raise ValueError("Ces trois valeurs sont trop déséquilibrées pour cette loi : essaie « PERT » avec des bornes.")
    k = np.log(9)
    s2, s3 = (b - a) / (2 * k), (1 - 2 * r) * (b - a) / (.8 * k)

    def Q(u):
        with np.errstate(all="ignore"):
            logit = np.log(u) - np.log1p(-u)
        return m + s2 * logit + s3 * (u - .5) * logit
    return _tag(_shaped(None, Q, -np.inf, np.inf, family=("metalog", (a, m, b))), None, symbols=symbols)


def exponential(mean=1):
    return gamma(1, mean)


def _kth(xs, k, largest):
    _not_one_vector(xs)
    k = int(k)
    if not 1 <= k <= len(xs):
        raise ValueError(f"Le rang k doit être entre 1 et {len(xs)}.")
    return RV("kth", xs, k=k if largest else len(xs) - k + 1)


def kth_largest(k, *xs): return _kth(xs, k, True)
def kth_smallest(k, *xs): return _kth(xs, k, False)
def maximum(*xs): return _kth(xs, 1, True)
def minimum(*xs): return _kth(xs, 1, False)
def total(*xs): return RV("add", _not_one_vector(xs))
def product(*xs): return RV("mul", _not_one_vector(xs))


def vector_of(*xs):
    """Un vecteur dont chaque élément est une des entrées, dans l'ordre ; un vecteur en entrée donne tous les siens."""
    if not xs:
        raise ValueError("Il faut au moins une loi.")
    xs = [as_rv(x) for x in xs]
    size = sum(x.dim or 1 for x in xs)
    if size > MAX_STACK:
        raise ValueError(f"Au plus {MAX_STACK} éléments dans ce vecteur (ici {size}).")
    return xs[0] if len(xs) == 1 and xs[0].dim else RV("stack", xs)


def _not_one_vector(xs):
    if len(xs) == 1 and as_rv(xs[0]).dim:
        raise ValueError("Une seule entrée, qui est un vecteur : pour combiner ses éléments, "
                         "utilise « Statistique d'un vecteur ».")
    return xs


def where(cond, a, b):
    """a si cond est non nul, sinon b."""
    return RV("where", (cond, a, b))


def mixture(p, a, b):
    """a avec probabilité p, sinon b."""
    if not 0 <= p <= 1:
        raise ValueError("La probabilité doit être entre 0 et 1.")
    return where(discrete([1, 0], [p, 1 - p]), a, b)


def _truth(x):
    x = as_rv(x)
    if x.dim:
        raise ValueError("Une condition porte sur un nombre : prends un élément du vecteur, ou résume-le.")
    return x if _is_event(x) else 1 - x.eq(0)


def all_of(*conds):
    """1 si toutes les conditions sont vraies, sinon 0."""
    return minimum(*map(_truth, conds))


def any_of(*conds):
    """1 si au moins une condition est vraie, sinon 0."""
    return maximum(*map(_truth, conds))


def none_of(*conds):
    """1 si aucune condition n'est vraie ; avec une seule condition, c'est « non »."""
    return 1 - any_of(*conds)


def at_least(k, *conds):
    """1 si au moins k conditions sont vraies, sinon 0."""
    return kth_largest(k, *map(_truth, conds))


def _in_order(low, high):
    if not (isinstance(low, RV) or isinstance(high, RV)) and not low <= high:
        raise ValueError("La limite basse doit être inférieure à la limite haute.")


def out_of_range(x, low, high):
    """1 si x sort de l'intervalle [low, high], sinon 0 : une pièce hors tolérance."""
    _in_order(low, high)
    return any_of(x < low, x > high)


def between(x, low, high):
    """1 si x est entre low et high, bornes comprises, sinon 0."""
    _in_order(low, high)
    return none_of(x < low, x > high)


def compound_sum(count, amount):
    """Somme de `count` nouveaux tirages indépendants de `amount`, où count est lui-même aléatoire."""
    count, amount = as_rv(count), as_rv(amount)
    if count.is_complex:
        raise ValueError(COUNTS)
    return RV("compound", (count, amount))


def _metric(kind, *xs, **options):
    return RV("metric", xs, kind=kind, options=options)


def expected_shortfall(x, p=0.05, side="above"):
    """Moyenne de x dans ses p pires cas (« expected shortfall ») : les plus grands, ou les plus petits avec side="below"."""
    if side not in ("above", "below"):
        raise ValueError('Pires cas : choisis "above" ou "below".')
    if not 1e-9 <= p <= .5:
        raise ValueError("La part de pires cas doit être entre 1e-9 et 0,5.")
    return _metric("shortfall", x, p=float(p), side=side)


def best_order(demand, under=5, over=1):
    """Quantité à prévoir pour une demande incertaine : `under`, coût d'une unité manquante ; `over`, d'une unité en trop."""
    if not (under > 0 and over > 0):
        raise ValueError("Les deux coûts doivent être positifs.")
    return _metric("order", demand, under=float(under), over=float(over))


def best_cut(h0, h1, prior=0.1, alarm=1, miss=10):
    """Seuil au moindre coût moyen : `prior`, part des cas H1 ; `alarm`, coût d'une fausse alerte ; `miss`, d'un cas manqué."""
    if not 0 < prior < 1:
        raise ValueError("La part de cas H1 doit être entre 0 et 1.")
    if not (alarm > 0 and miss > 0):
        raise ValueError("Les deux coûts doivent être positifs.")
    return _metric("cut", h0, h1, prior=float(prior), alarm=float(alarm), miss=float(miss))


def return_level(x, years=100, life=50):
    """Valeur dépassée en moyenne une fois toutes les `years` périodes ; x est le maximum d'une période."""
    if not (years > 1 and life > 0):
        raise ValueError("La période de retour doit être supérieure à 1, et la durée positive.")
    if years > 1e12:
        raise ValueError("Période de retour : au plus 10¹², au-delà le calcul n'a plus de chiffre juste.")
    return _metric("return", x, years=float(years), life=float(life))


def uptime(up, down, units=1, need=1, period=8760):
    """Part du temps où au moins `need` machines sur `units` marchent. up : durée de marche ; down : durée de réparation."""
    if not 1 <= need <= units <= 100:
        raise ValueError("Il faut au moins autant de machines que de machines nécessaires (au plus 100).")
    if not period > 0:
        raise ValueError("La période doit être positive.")
    return _metric("availability", up, down, units=int(units), need=int(need), period=float(period))


def estimate_precision(x, n=30, what="mean", level=0.95, goal=0.1):
    """Demi-largeur de l'intervalle de confiance d'une estimation après n mesures de x : what "mean", "std" ou "median"."""
    if what not in ("mean", "std", "median"):
        raise ValueError('Estimer : choisis "mean", "std" ou "median".')
    if not (n >= 2 and 0 < level < 1 and goal > 0):
        raise ValueError("Il faut au moins 2 mesures, une confiance entre 0 et 1 et une précision positive.")
    return _metric("precision", x, n=int(n), what=what, level=float(level), goal=float(goal))


def forecast_check(x, data):
    """Part des résultats observés `data` tombés dans l'intervalle à 80 % prévu par la loi de x."""
    return _metric("check", x, data=tuple(map(float, data)))


def interim_risk(looks=5, alpha=0.05, rule="obf", power=0.9):
    """Risque réel de fausse alerte d'un essai regardé `looks` fois : rule "none", "pocock" ou "obf" (O'Brien-Fleming)."""
    if rule not in ("none", "pocock", "obf"):
        raise ValueError('Règle : choisis "none", "pocock" ou "obf".')
    if not (1 <= looks <= 20 and 1e-6 <= alpha <= .5 and .05 <= power <= .999):
        raise ValueError("De 1 à 20 regards, un risque entre 0,000001 et 0,5, une puissance entre 0,05 et 0,999.")
    return _metric("interim", looks=int(looks), alpha=float(alpha), rule=rule, power=float(power))


def drawn_law(points):
    """Loi dont la densité suit une courbe dessinée : [(x, hauteur)], en segments de droite. La hauteur totale est sans importance."""
    pts = sorted((float(x), max(float(h), 0.0)) for x, h in points)
    x, h = (np.array(v) for v in zip(*pts)) if len(pts) >= 2 else (np.zeros(1), np.zeros(1))
    if len(x) < 2 or (np.diff(x) <= 0).any() or not h.any():
        raise ValueError("Dessine une courbe avec au moins deux points différents, et au moins un au-dessus de zéro.")
    d = np.diff(x)
    c = np.concatenate([[0], np.cumsum(d * (h[1:] + h[:-1]) / 2)])
    h, c = h / c[-1], c / c[-1]
    slope = np.diff(h) / d

    def F(v):
        v = np.clip(np.asarray(v, float), x[0], x[-1])
        i = np.clip(np.searchsorted(x, v, side="right") - 1, 0, len(d) - 1)
        t = v - x[i]
        return np.clip(c[i] + t * (h[i] + slope[i] * t / 2), 0, 1)

    def Q(u):
        u = np.asarray(u, float)
        i = np.clip(np.searchsorted(c, u, side="left") - 1, 0, len(d) - 1)
        r = np.maximum(u - c[i], 0)
        root = np.sqrt(np.maximum(h[i] ** 2 + 2 * slope[i] * r, 0))
        with np.errstate(all="ignore"):
            t = 2 * r / (h[i] + root)
        return x[i] + np.clip(np.nan_to_num(t), 0, d[i])
    m = [float((d * ((h[:-1] * (3 * a ** 2 + 2 * a * d + d * d / 2) + h[1:] * (3 * a ** 2 + 4 * a * d + 1.5 * d * d)) / 6)).sum()) if two else
         float((d * (h[:-1] * (3 * a + d) + h[1:] * (3 * a + 2 * d)) / 6).sum()) for two, a in ((False, x[:-1]), (True, x[:-1]))]
    keep = h > 0
    first, last = np.flatnonzero(keep)[[0, -1]]
    return _shaped(F, Q, x[max(first - 1, 0)], x[min(last + 1, len(x) - 1)], m[0], math.sqrt(max(m[1] - m[0] ** 2, 0)), ("drawn", tuple(pts[:1])))


def detect(h0, h1, pfa):
    """Test « h1 dépasse le seuil », seuil réglé pour que h0 le dépasse avec probabilité pfa.

    h0 : statistique de test sous bruit seul ; h1 : la même avec signal. Le résultat vaut
    1 en cas de détection : son espérance est la probabilité de détection.
    """
    if not 1e-12 <= pfa < 1:
        raise ValueError("La fausse alarme doit être entre 10⁻¹² et 1.")
    return _tag(RV("detect", (h0, h1), pfa=float(pfa)), ("detect", (pfa,)))


def threshold(x, p, side="above"):
    """Seuil s tel que P(x > s) = p, ou P(x < s) = p avec side="below".

    C'est un nombre, réglé sur la loi de x : on peut le comparer à x ou à toute autre variable.
    """
    if side not in ("above", "below"):
        raise ValueError('Seuil : choisis "above" ou "below".')
    if not 1e-9 <= p <= 1 - 1e-9:
        raise ValueError("La probabilité doit être entre 1e-9 et 1 - 1e-9.")
    return _tag(RV("threshold", (as_rv(x),), p=float(p), side=side), ("threshold", (p,)))


def _versus(kind, a, b, method, **params):
    if method not in ("auto", "simulation"):
        raise ValueError('Méthode : choisis "auto" ou "simulation".')
    return RV("versus", (a, b), kind=kind, method=method, options=params)


def law_distance(a, b, measure="ks", method="auto"):
    """Écart entre les lois de a et de b : "ks" (Kolmogorov), "tv" (variation totale), "w1" (Wasserstein), "kl" (Kullback-Leibler, en nats).

    C'est un nombre : il ne dépend que des deux lois, pas de la façon dont a et b sont liés.
    Entre complexes, "ks" et "w1" se mesurent dans la direction du plan où les deux lois diffèrent le plus.
    method="simulation" refait le calcul par tirages, même quand il existe un calcul exact.
    """
    if measure not in versus.MEASURES:
        raise ValueError(f"Mesure inconnue : {measure}. Choix : {', '.join(versus.MEASURES)}")
    return _versus("distance", a, b, method, measure=measure)


def dependence(x, y, measure="pearson", part="abs", method="auto"):
    """À quel point x et y sont liés, sur les mêmes tirages : "pearson" (corrélation), "spearman" (corrélation des rangs),
    "explained" (part de la variance de y expliquée par x, entre 0 et 1, même si le lien n'est pas une droite).

    Pour une entrée complexe, `part` choisit ce qu'on regarde : "abs", "real" ou "imag".
    """
    if measure not in joint.MEASURES:
        raise ValueError(f"Mesure inconnue : {measure}. Choix : {', '.join(joint.MEASURES)}")
    if part not in ("abs", "real", "imag"):
        raise ValueError('Partie : choisis "abs", "real" ou "imag".')
    return _versus("joint", as_rv(x), as_rv(y), method, measure=measure, part=part)


def _seen(x, part):
    return x.apply(part) if x.is_complex else x


def roc_area(a, b, method="auto"):
    """Aire sous la courbe ROC : probabilité qu'un tirage de b dépasse un tirage indépendant de a (0,5 : indiscernables)."""
    return _versus("roc", a, b, method)


def quantile_match(a, b, part="abs", method="auto"):
    """Corrélation entre les quantiles de a et de b : 1 si les lois ont la même forme, à une échelle et un décalage près.

    Pour des complexes, part choisit ce qui est comparé : "abs" (module), "real" ou "imag".
    """
    if part not in ("abs", "real", "imag"):
        raise ValueError('Choisis "abs", "real" ou "imag".')
    return _versus("qq", a, b, method, part=part)


def likely_first(a, b, x, prior=0.5, method="auto"):
    """Probabilité que la valeur x vienne de a plutôt que de b, sachant que a a la probabilité `prior` au départ."""
    if not 0 < prior < 1:
        raise ValueError("La probabilité de A doit être entre 0 et 1.")
    return _versus("likelihood", a, b, method, x=complex(x) if np.iscomplexobj(x) else float(x), prior=float(prior))


def test_power(a, b, n=30, alpha=0.05, test="means", goal=0.9, method="auto"):
    """Probabilité qu'un test voie que a et b diffèrent, avec n mesures de chaque.

    test : "means" (Student), "ranks" (Mann-Whitney) ou "cdfs" (Kolmogorov) ; alpha : risque de fausse alerte.
    """
    if test not in versus.TESTS:
        raise ValueError(f"Test inconnu : {test}. Choix : {', '.join(versus.TESTS)}")
    if not 2 <= n <= versus.MAX_N:
        raise ValueError(f"Il faut entre 2 et {versus.MAX_N} mesures de chaque.")
    if not (1e-6 <= alpha < 1 and 0 < goal < 1):
        raise ValueError("Les probabilités doivent être entre 0 et 1.")
    return _versus("power", a, b, method, n=int(n), alpha=float(alpha), goal=float(goal), test=test)


test_power.__test__ = False         # ce n'est pas un test de pytest


def _level(p, side):
    return 1 - p if side == "above" else p


def given(x, cond):
    """Loi de x sachant que cond est vrai : given(x, x > 2), given(cible, alarme).

    Le résultat est un nouveau tirage, indépendant de x. Une égalité entre gaussiennes,
    comme given(x, (x + y).eq(3)), est comprise comme « x + y vaut exactement 3 ».
    """
    x, cond = as_rv(x), as_rv(cond)
    if x.dim or cond.dim:
        raise ValueError("« Loi conditionnelle X | C » porte sur des nombres : résume d'abord le vecteur, ou prends un élément.")
    return RV("given", (x, cond))


def prob(cond):
    """Probabilité d'un événement : prob(x >= 10)."""
    return cond.mean()


# --- opérations élémentaires ----------------------------------------------
DB = 10 / np.log(10)
NOT_POSITIVE = ("Les décibels d'une puissance demandent une valeur strictement positive : "
                "prends d'abord le module carré, ou choisis « Amplitude ».")


def _db(x):
    if (np.asarray(x) <= 0).any():
        raise ValueError(NOT_POSITIVE)
    return 10 * np.log10(x)


def _db20(x):
    if (np.asarray(x) == 0).any():
        raise ValueError("Zéro n'a pas de valeur en décibels.")
    return 20 * np.log10(np.abs(x))


FUNCTIONS = {
    "db": _db, "db20": _db20,
    "abs": np.abs, "square": np.square, "sqrt": np.sqrt, "exp": np.exp, "log": np.log,
    "abs2": lambda x: np.abs(x) ** 2, "real": np.real, "imag": np.imag, "phase": np.angle,
    "floor": np.floor, "ceil": np.ceil, "round": np.round,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "tanh": np.tanh,
}
COMPLEX_FUNCTIONS = ("abs", "abs2", "real", "imag", "phase", "square", "db20")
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
        if n.op in NUMBERS:
            continue
        if n.op == "source" or n.op in OPAQUE:
            if not (n.op == "source" and isinstance(n.params["law"], Discrete)
                    and n.params["law"].is_point):
                out.add(n)
        else:
            todo.extend(n.inputs)
    return out, seen


NEVER = ("La condition n'arrive jamais, ou sa probabilité est nulle. Pour une valeur exacte d'une variable "
         "continue, utilise un petit intervalle, par exemple X > 2,9 et X < 3,1.")
# fonction : (plus petite valeur prise, réciproque, paire ?)
INVERSE = {"abs": (0, lambda t: t, True), "square": (0, np.sqrt, True), "abs2": (0, np.sqrt, True),
           "exp": (0, np.log, False), "log": (-np.inf, np.exp, False), "sqrt": (0, np.square, False),
           "db": (-np.inf, lambda t: 10 ** (t / 10), False), "db20": (-np.inf, lambda t: 10 ** (t / 20), True)}


def _intersect(a, b):
    out = [(max(p, r), min(q, s)) for p, q in a for r, s in b]
    return sorted((p, q) for p, q in out if p < q)


def _union(parts):
    out = []
    for p, q in sorted(parts):
        if out and p <= out[-1][1]:
            out[-1] = out[-1][0], max(q, out[-1][1])
        else:
            out.append((p, q))
    return out


class ExactSolver:
    """Calcule les lois exactement.

    Si deux entrées d'un nœud dépendent d'un même tirage, on énumère les valeurs
    de ce tirage (conditionnement), puis on recombine les cas.
    """

    def __init__(self):
        self.memo, self.failed, self.cases = {}, {}, 0
        self.names = {}         # nœud -> nom du bloc, pour l'écrire dans les formules
        self.cells = False      # vrai pendant `last_chance`
        self.meshed = {}        # nœud calculé par `mesh` -> tirages de départ parcourus
        self.pivots = {}        # (x, condition) -> variable commune par laquelle on est passé
        self.how = {}           # (x, condition) -> façon dont la loi conditionnelle a été trouvée, pour l'écrire
        self.forms = {}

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

    def learnable(self, node):
        """Forme (clé, valeurs) dont la règle manque pour ce nœud simulé, ou None."""
        key = node, frozenset()
        return getattr(self.failed.get(key) or self.memo.get(key), "form", None)

    def _solve(self, node, env):
        if node.op == "source":
            return node.params["law"]
        if node.op == "repeat":
            return _repeat(self.law(node.inputs[0]), **node.params)
        if node.op == "given":
            return self._given(*node.inputs)
        if node.op == "threshold":
            return Discrete.point(self.law(node.inputs[0]).quantile(_level(**node.params)))
        if node.op == "metric":
            kind, options = node.params["kind"], node.params["options"]
            if kind in metrics.TOGETHER:            # ce qui compte est la façon dont les entrées bougent ensemble
                detail = metrics.TOGETHER[kind].exact(self, node.inputs, options)
                if detail is None:
                    raise NotExact
            else:
                detail = metrics.compute(kind, [self.law(i) for i in node.inputs], options)
            node.detail = np.inf, detail
            return _number(detail["value"])
        if node.op == "made":
            return node.params["spec"].law(lambda i: self.law(node.inputs[i]))
        if node.op == "compound":
            return _compound(*map(self.law, node.inputs))
        if node.op == "versus":
            kind, method, options = (node.params[k] for k in ("kind", "method", "options"))
            if kind == "joint":
                return self._joint(node, method, options)
            if method == "simulation":
                raise NotExact
            detail, exact = versus.compute(kind, *(self.law(i) for i in node.inputs), options)
            node.detail = np.inf, detail
            if not exact:           # lois exactes, test simulé : _draw reprend ce résultat
                raise NotExact
            return Discrete.point(detail["value"])
        if node.op == "detect":         # le seuil ne dépend que de la loi de h0
            h0, h1 = node.inputs
            seuil = self.law(h0).quantile(1 - node.params["pfa"])
            p = float(self.law(h1, env).sf(seuil))
            return Discrete([1, 0], [p, 1 - p])
        gaussian = self._gaussian(node)
        if gaussian is not None:
            return gaussian
        if node.op == "component":      # d'un vecteur non gaussien
            source = node.inputs[0]
            if source.op == "source":
                return source.params["law"].component
            if source.op == "made":
                return source.params["spec"].component(node.params["i"], lambda i: self.law(source.inputs[i]))
            return _repeat(self.law(source.inputs[0][node.params["i"]]), **source.params)
        if node.op == "reduce":
            return self._reduce(node)
        if node.dim:
            if self.iid(node):
                return IidVector(self.law(node[0]), node.dim)
            return MixedVector(self._parts(node), node.is_complex)
        if node.op == "apply" and node.inputs[0].op == "convert" and node.inputs[0].is_complex and node.params["f"] in ("real", "imag"):
            x = node.inputs[0]          # chaque partie passe dans son propre convertisseur
            return self.law(x.inputs[0].apply(node.params["f"]).convert(**x.params), env)
        if node.op in ("gt", "ge", "eq") and node.inputs[0] is node.inputs[1]:        # le même fil des deux côtés
            return Discrete.point(float(node.op != "gt"))
        try:
            return self._joined(node, env)
        except NotExact:
            if env or not self.cells or (found := self._mesh(node)) is None:
                raise
            return found

    def last_chance(self, node):
        """Loi d'un nœud sans formule exacte, avec le droit de découper en cases. Une probabilité trop petite pour cela est refusée."""
        from .mesh import SMALL
        self.cells, self.failed = True, {}
        try:
            law = self.law(node)
            rare = [node.params["p"]] if node.op == "threshold" else [node.params["pfa"], law.mean] if node.op == "detect" else [law.mean] if _is_event(node) else []
            if self.numeric(node) and any(min(p, 1 - p) < SMALL for p in rare):
                self.memo.pop((node, frozenset()), None)
                self.meshed.pop(node, None)
                raise NotExact
            return law
        finally:
            self.cells = False

    def _joined(self, node, env):
        """Combine les entrées ; si elles partagent un tirage, cas par cas selon sa valeur."""
        shared = self._shared(node, env)
        if shared is not None and node.op == "kth" and len(node.inputs) == 2 and not env and (pair := self._linked_pair(node)):
            return pair
        if shared is None:
            return _combine(node, [self.law(i, env) for i in node.inputs])
        pivot = self.law(shared, env)
        if isinstance(pivot, Continuous) and _is_event(node):
            region = self._region(node, shared)
            if region is not None:
                p = float(sum(pivot.cdf(b) - pivot.cdf(a) for a, b in region))
                return Discrete([1, 0], [p, 1 - p])
        if not isinstance(pivot, Discrete):
            raise NotExact
        self.cases += len(pivot.values)
        if self.cases > MAX_CASES:
            raise NotExact
        return _mix([self.law(node, env | {shared: float(v)}) for v in pivot.values], pivot.probs)

    def _parts(self, x):
        """Les lois des morceaux de x, s'ils ne partagent aucun tirage : ses entrées, ou à défaut ses éléments."""
        nodes = x.inputs if x.op == "stack" else [x[i] for i in range(x.dim)]
        if any(n.is_complex != x.is_complex for n in nodes):
            raise NotExact          # réel et complexe mêlés
        used = set()
        for n in nodes:
            sources = _reaches(n, ())[0]
            if sources & used:
                raise NotExact
            used |= sources
        return [self.law(n) for n in nodes]

    def iid(self, x):
        """Les composantes de x sont-elles indépendantes et de même loi ?

        Oui si x ne combine, composante par composante, que des vecteurs qui le sont :
        un scalaire aléatoire commun ou un résumé du vecteur lierait les composantes.
        """
        if not x.dim:
            return False
        sources, seen = _reaches(x, ())
        if any(n.op in ("component", "reduce", "detect", "versus", "metric", "stack") for n in seen):
            return False
        for s in sources:
            if not s.dim:
                return False
            if s.op == "repeat":
                if not self.iid(s.inputs[0]):
                    return False
                continue
            law = s.params.get("law")
            if isinstance(law, VectorNormal):
                var = law.cov[0, 0]
                if (law.mean != law.mean[0]).any() or np.abs(law.cov - var * np.eye(law.dim)).max() > 1e-12 * abs(var):
                    return False
            elif not isinstance(law, IidVector):
                return False
        return bool(sources)

    def _given(self, x, cond):
        gaussian = self._given_equal(x, cond)
        if gaussian is not None:
            return gaussian
        if cond.op == "eq" and any(isinstance(self.law(i), ComplexLaw) for i in cond.inputs):
            raise ValueError(NEVER)
        try:
            p = self.law(cond)
            p = float(p.probs[p.values != 0].sum()) if isinstance(p, Discrete) else 1.0
        except NotExact:
            p = None
        if p is not None and p <= 1e-4 and (far := self._far(x, cond, p)) is not None:
            return far
        if not _reaches(x, ())[0] & _reaches(cond, ())[0]:
            self.how[x, cond] = "free", None, p
            return self.law(x)          # condition sans rapport avec x
        try:
            law = self.law(x)
        except NotExact:
            law = None
        if isinstance(law, Discrete):
            out = float(law.values.max()) + 1       # valeur repère : « condition fausse »
            try:
                both = self.law(where(cond, x, out))
            except NotExact:
                return self._given_pivot(x, cond)
            keep = both.values < out - 0.5
            return Discrete(both.values[keep], both.probs[keep] / both.probs[keep].sum())
        if law is not None and not isinstance(law, Continuous):
            raise NotExact
        if law is not None and p is not None and p >= 1e-6 and self._region(cond, x) is None:
            # x si la condition est vraie, sinon une copie indépendante de x : on retire ensuite la copie.
            try:
                both = self.law(where(cond, x, x.fresh()))
                if isinstance(both, Continuous):
                    self.how[x, cond] = "weight", None, p
                    return Continuous(lambda t: (both.F(t) - (1 - p) * law.F(t)) / p, law.lo, law.hi, cost=_cost(both.cost + law.cost))
            except NotExact:
                pass
        return self._given_pivot(x, cond)

    def _far(self, x, cond, p):
        """x loin dans sa queue : None si le calcul habituel suffit, une erreur claire si la condition n'arrive jamais."""
        try:
            law = self.law(x)
        except NotExact:
            law = None
        if isinstance(law, Discrete) and law.whole is not None and cond.op in ("gt", "ge") and x in cond.inputs:
            left = cond.inputs[0] is x
            c = self._point(cond.inputs[1 if left else 0])
            if c is not None:
                edge = np.floor(c) + 1 if (cond.op == "gt") == left else np.ceil(c)
                low, high = (edge if left else -np.inf), (np.inf if left else (np.ceil(c) - 1 if cond.op == "gt" else np.floor(c)))
                found = pivot.far_values(law, low, high)
                if found:
                    self.how[x, cond] = "tail", None, found[1]
                    return found[0]
        if p > 1e-300:
            return None
        region = self._region(cond, x) if isinstance(law, (Continuous, Discrete)) else None
        if region is None:
            raise ValueError(NEVER)
        lo, hi = (law.lo, law.hi) if isinstance(law, Continuous) else law.whole.support() if law.whole is not None else (law.values[0], law.values[-1])
        if isinstance(law, Continuous) and any(max(a, lo) < min(b, hi) for a, b in region):
            known = pivot.restrict(law, region)
            if known[0] is None:
                raise ValueError("Condition trop rare pour être calculée : moins d'une chance sur 10^290. Rapproche le seuil des valeurs de X.")
            self.how[x, cond] = "region", region, known[1]
            return known[0]
        show = lambda v: f"{v:.6g}".replace(".", ",")
        bounds = f"va de {show(lo)} à {show(hi)}" if np.isfinite(lo) and np.isfinite(hi) else f"ne descend jamais sous {show(lo)}" if np.isfinite(lo) else f"ne dépasse jamais {show(hi)}"
        raise ValueError(f"La condition n'arrive jamais : X {bounds}. Change le seuil." if np.isfinite(lo) or np.isfinite(hi) else NEVER)

    def _given_pivot(self, x, cond):
        """x et la condition ne se touchent que par S : la condition change la loi de S, puis S donne celle de x."""
        if x.dim or x.is_complex:
            raise NotExact
        seen = _reaches(x, ())[1] & _reaches(cond, ())[1]
        for s in sorted((n for n in seen if not n.dim and not n.is_complex), key=lambda n: (n is not x, -len(_reaches(n, ())[0]))):
            inner, by_x, by_cond = _reaches(s, ())[0], _reaches(x, {s})[0], _reaches(cond, {s})[0]
            if not inner or inner & by_x or inner & by_cond or by_x & by_cond:
                continue
            try:
                law = self.law(s)
                if not isinstance(law, Continuous):
                    continue
                region = self._region(cond, s)
                if region is not None:
                    known = pivot.restrict(law, region)
                    if known[0] is None:
                        raise ValueError(NEVER)
                else:
                    def chance(v):
                        r = self.law(_swap(cond, s, RV("source", law=Discrete.point(v))))
                        if not isinstance(r, Discrete):
                            raise NotExact
                        return float(r.probs[r.values != 0].sum())
                    known = pivot.weigh(law, chance)
                if known is None:
                    continue
                self.how[x, cond] = "region" if region is not None else "weight", region, known[1]
                if s is x:
                    return known[0]
                self.how[x, cond], self.pivots[x, cond] = ("swap", None, known[1]), s
                try:
                    return self.law(_swap(x, s, RV("source", law=known[0])))
                except NotExact:
                    out = pivot.blend(known[0], lambda v: self.law(_swap(x, s, RV("source", law=Discrete.point(v)))))
                    if out is not None:
                        self.how[x, cond] = "through", None, known[1]
                        return out
            except NotExact:
                continue
        raise NotExact

    def _joint(self, node, method, options):
        x, y = node.inputs
        a, b = (_seen(i, options["part"]) for i in (x, y))
        if options["measure"] != "spearman":
            for i, name in ((a, "X"), (b, "Y")):
                try:
                    law = self.law(i)
                except NotExact:
                    continue
                if not np.isfinite(law.std):
                    raise ValueError(f"{name} a une variance infinie : cette mesure n'existe pas. Choisis la corrélation des rangs.")
        if method == "simulation":
            raise NotExact
        if not _reaches(x, ())[0] & _reaches(y, ())[0]:
            rho, form = 0.0, {"independent": True}
        else:
            pair = self._pair(x, y, options["part"])
            if pair is None:
                raise NotExact
            vx, vy, link = pair
            rho, form = link / np.sqrt(vx * vy), {"cov": [vx, link, vy]}
        n = min(20_000, MAX_DRAWS // max(_draw_cost(node), 1))
        s = Sampler(max(n, 2_000), 0)
        node.detail = np.inf, joint.settle(joint.look(np.broadcast_to(s.sample(a), s.n), np.broadcast_to(s.sample(b), s.n), **options), rho, form)
        return Discrete.point(node.detail[1]["value"])

    def _pair(self, x, y, part):
        """(Var X, Var Y, Cov) si le couple est gaussien, sinon None. Complexes : même partie des deux côtés, bruit circulaire."""
        if x.is_complex != y.is_complex or x.is_complex and part == "abs":
            return None
        fx, fy = self._linear(x), self._linear(y)
        if not (fx and fy and fx[0] and fy[0]):
            return None

        def cov(f, g):
            return sum((f[s] @ self._spread(s) @ g[s].conj().T).item() for s in f if s in g)
        if len({s.is_complex for s in (*fx[0], *fy[0])}) != 1:
            return None
        half = .5 if x.is_complex else 1
        vx, vy, link = (float(half * np.real(cov(f, g))) for f, g in ((fx[0], fx[0]), (fy[0], fy[0]), (fx[0], fy[0])))
        return (vx, vy, link) if min(vx, vy) > 0 else None

    def _spread(self, s):
        law = self.law(s)
        if isinstance(law, VectorNormal):
            return law.cov
        return np.array([[law.var if isinstance(law, ComplexNormal) else law.normal[1] ** 2]])

    def _given_equal(self, x, cond):
        """x sachant a = b, tous gaussiens : conditionnement linéaire classique."""
        if cond.op != "eq":
            return None
        fx, (fa, fb) = self._linear(x), map(self._linear, cond.inputs)
        if not (fx and fa and fb):
            return None
        d = {s: m for s, m in fa[0].items()}
        for s, m in fb[0].items():
            d[s] = d[s] - m if s in d else -m
        laws = {s: self.law(s) for s in {*fx[0], *d}}
        if len({s.is_complex for s in laws}) != 1 or not d:
            return None

        def moment(s):
            law = laws[s]
            if isinstance(law, VectorNormal):
                return law.mean, law.cov
            if isinstance(law, ComplexNormal):
                return np.array([law.mean]), np.array([[law.var]])
            return np.array([law.normal[0]]), np.array([[law.normal[1] ** 2]])

        def cov(f, g):
            return complex(sum((f[s] @ moment(s)[1] @ g[s].conj().T).item() for s in f if s in g))

        def mean(f, c):
            return complex(np.ravel(c)[0]) + complex(sum((m @ moment(s)[0]).item() for s, m in f.items()))
        vd, vx, link = cov(d, d).real, cov(fx[0], fx[0]).real, cov(fx[0], d)
        if vd <= 1e-14 * max(vx, 1e-300):
            return None
        m = mean(*fx) - link / vd * mean(d, fa[1] - fb[1])
        v = vx - abs(link) ** 2 / vd
        is_complex = next(iter(laws)).is_complex
        return _gaussian_law(m if is_complex else m.real, v if v > 1e-12 * vx else 0, is_complex)

    def _region(self, cond, x):
        """Valeurs de x qui rendent cond vraie : intervalles disjoints croissants, ou None."""
        if cond.op in ("gt", "ge"):
            for i, (f, c) in enumerate((cond.inputs, cond.inputs[::-1])):
                c = self._point(c)
                if c is not None:
                    return self._pull(f, x, [(c, np.inf)] if i == 0 else [(-np.inf, c)])
            return None
        if cond.op == "sub" and self._point(cond.inputs[0]) == 1 and _is_event(cond.inputs[1]):       # « non »
            inner = self._region(cond.inputs[1], x)
            if inner is None:
                return None
            ends = [-np.inf, *(v for part in inner for v in part), np.inf]
            return [(a, b) for a, b in zip(ends[::2], ends[1::2]) if a < b]
        both = cond.op == "mul" or cond.op == "kth" and cond.params["k"] == len(cond.inputs)
        if not both and not (cond.op == "add" or cond.op == "kth" and cond.params["k"] == 1):
            return None
        regions = [self._region(i, x) for i in cond.inputs]
        if any(r is None for r in regions):
            return None
        return reduce(_intersect if both else lambda a, b: _union(a + b), regions)

    def _point(self, node):
        law = self.law(node)
        return float(law.values[0]) if isinstance(law, Discrete) and law.is_point else None

    def _pull(self, f, x, region):
        """{x : f(x) dans region}, pour f obtenue de x par des opérations simples."""
        if f is x:
            return region
        if f.op == "apply" and f.params["f"] in INVERSE:
            lo, inverse, even = INVERSE[f.params["f"]]
            with np.errstate(all="ignore"):
                part = [(float(inverse(a)), float(inverse(b))) for a, b in _intersect(region, [(lo, np.inf)])]
            return self._pull(f.inputs[0], x, _union(part + [(-b, -a) for a, b in part]) if even else part)
        if f.op not in ("add", "sub", "mul", "div") or len(f.inputs) != 2:
            return None
        (a, b), (ca, cb) = f.inputs, map(self._point, f.inputs)
        if (ca is None) == (cb is None):
            return None
        c, inner = (cb, a) if ca is None else (ca, b)
        if f.op == "div" and ca is not None or f.op in ("mul", "div") and c == 0:
            return None
        g = {"add": lambda t: t - c, "mul": lambda t: t / c, "div": lambda t: t * c,
             "sub": (lambda t: t + c) if ca is None else (lambda t: c - t)}[f.op]
        return self._pull(inner, x, _union([tuple(sorted((g(lo), g(hi)))) for lo, hi in region]))

    def _linear(self, node):
        """Écrit node = somme des M·source + c, sur des sources gaussiennes.

        Rend ({source: M}, c), M de taille (dim, dim de la source), ou None si node
        n'est pas une combinaison linéaire. Traite les corrélations exactement.
        """
        if node not in self.forms:
            self.forms[node] = self._linear_form(node)
        return self.forms[node]

    def _linear_form(self, node):
        op = node.op
        if op == "source" or op in OPAQUE or op in NUMBERS:
            try:
                law = self.law(node)
            except (NotExact, ValueError):
                return None
            if isinstance(law, Discrete) and law.is_point:
                return {}, law.values
            if isinstance(law, (VectorNormal, ComplexNormal)) or getattr(law, "normal", None):
                size = node.dim or 1
                return {node: np.eye(size)}, np.zeros(size)
            return None
        if op not in ("add", "sub", "mul", "div", "component", "reduce", "stack"):
            return None
        forms = [self._linear(i) for i in node.inputs]
        if any(f is None for f in forms):
            return None
        if op == "stack":           # un bloc de lignes par entrée, des zéros là où une source n'intervient pas
            sizes = [i.dim or 1 for i in node.inputs]
            wide = {s: m.shape[1] for terms, _ in forms for s, m in terms.items()}
            rows = {s: np.vstack([np.broadcast_to(terms[s], (n, w)) if s in terms else np.zeros((n, w)) for (terms, _), n in zip(forms, sizes)]) for s, w in wide.items()}
            return rows, np.concatenate([np.broadcast_to(c, n) for (_, c), n in zip(forms, sizes)])
        if op in ("component", "reduce"):
            terms, c = forms[0]
            if op == "component":
                pick = lambda m: m[[node.params["i"]]]
            elif node.params["agg"] in ("sum", "mean"):
                pick = lambda m: getattr(m, node.params["agg"])(axis=0, keepdims=True)
            else:
                return None
            return {s: pick(m) for s, m in terms.items()}, pick(c)
        if op in ("add", "sub"):
            out, const = dict(forms[0][0]), forms[0][1]
            sign = 1 if op == "add" else -1
            # Un scalaire ajouté à un vecteur s'étend à toutes ses composantes.
            for terms, c in forms[1:]:
                const = const + sign * c
                for s, m in terms.items():
                    out[s] = out[s] + sign * m if s in out else sign * m
            return out, const
        factor, varying = 1.0, None
        for i, (terms, c) in enumerate(forms):
            if terms:
                if varying is not None or op == "div" and i:
                    return None
                varying = terms, c
            elif op == "div" and i:
                if c[0] == 0:
                    return None
                factor /= c[0]
            else:
                factor *= c[0]
        if varying is None:
            return None if op == "div" else ({}, np.array([factor]))
        return {s: m * factor for s, m in varying[0].items()}, varying[1] * factor

    def _moments(self, node):
        """(moyenne, covariance, complexe ?) si node est gaussien, sinon None."""
        form = self._linear(node)
        if not form or not form[0]:
            return None
        laws = {s: self.law(s) for s in form[0]}
        kinds = {s.is_complex for s in laws}
        if len(kinds) > 1:
            return None         # réel + complexe : gaussien, mais pas circulaire
        size = node.dim or 1
        mean, cov = np.broadcast_to(form[1], size), 0
        for s, m in form[0].items():
            law = laws[s]
            if isinstance(law, VectorNormal):
                mu, c = law.mean, law.cov
            elif isinstance(law, ComplexNormal):
                mu, c = np.array([law.mean]), np.array([[law.var]])
            else:
                mu, c = np.array([law.normal[0]]), np.array([[law.normal[1] ** 2]])
            m = np.broadcast_to(m, (size, m.shape[1]))
            mean, cov = mean + m @ mu, cov + m @ c @ m.T
            # Variance nulle à l'arrondi près, par exemple x - x.
            noise = 1e-14 * (np.abs(m) ** 2 @ np.diag(c).real + np.abs(m @ mu) ** 2 * 1e-14)
            zero = np.diag(cov).real <= noise
            if zero.any():
                cov = np.where(zero[:, None] | zero[None, :], 0, cov)
        return mean, cov, kinds.pop()

    def _mesh(self, node):
        """Entrées liées, quelles que soient les lois et l'opération : on parcourt les tirages de départ (voir `mesh`)."""
        from . import mesh
        if node.dim or node.is_complex or len(node.inputs) < 2:
            return None
        mine = [self._draws(i) for i in node.inputs]
        if not any(a & b for k, a in enumerate(mine) for b in mine[:k]):
            return None          # entrées indépendantes : ce n'est pas le lien qui bloque
        if node.op in ("gt", "ge", "eq"):          # A > B : le signe de A − B
            apart = node.inputs[0] - node.inputs[1]
            gap = self.law(apart)
            if apart in self.meshed:
                self.meshed[node] = self.meshed[apart]
            p = 0.0 if node.op == "eq" else float(gap.sf(0))
            return Discrete([1, 0], [p, 1 - p]) if isinstance(gap, Continuous) else None
        axes, todo = {}, list(node.inputs)
        while todo:
            n = todo.pop()
            own = self._draws(n)
            if not own or n in axes:
                continue
            alone = not n.dim and not n.is_complex and not own & self._draws(node, n)
            try:
                law = self.law(n) if alone or n.op in ("source", "component") or n.op in OPAQUE else None
            except NotExact:
                law = None
            if law is not None and isinstance(law, (Continuous, Discrete)):
                axes[n] = law
            elif n.op in ("source", "component") or n.op in OPAQUE or len(axes) > 12:
                return None
            else:
                todo.extend(n.inputs)
        kept = {}          # le même élément d'un vecteur peut apparaître sous plusieurs formes
        for n in axes:
            kept.setdefault(frozenset(self._draws(n)), []).append(n)
        groups = list(kept.values())
        if any(len(g) > 1 and (any(n.op != "component" for n in g) or len({n.params["i"] for n in g}) > 1) for g in groups) or any(a & b for k, a in enumerate(kept) for b in list(kept)[:k]):
            return None
        fixed = {n: self.law(n).values[0] for n in _reaches(node, set(axes))[1] if n.op in NUMBERS}

        def run(values):
            sampler = Sampler(len(values[0]), None)
            sampler.cache |= {n: v for g, v in zip(groups, values) for n in g} | fixed
            return sampler.sample(node)
        if (out := mesh.solve([axes[g[0]] for g in groups], run)) is not None:
            self.meshed[node] = [g[0] for g in groups]
        return out

    def numeric(self, node):
        """Le résultat passe-t-il par un découpage en cases, ici ou en amont ?"""
        todo, seen = [node], set()
        while todo:
            n = todo.pop()
            if n in self.meshed:
                return True
            if n not in seen:
                seen.add(n)
                todo.extend(n.inputs)
        return False

    def _draws(self, node, stop=None):
        """Tirages de départ de node, sans passer par `stop` ; chaque élément d'un vecteur de tirages indépendants compte à part."""
        out, todo, seen = set(), [node], set()
        while todo:
            n = todo.pop()
            if n in seen or n is stop:
                continue
            seen.add(n)
            if n.op in NUMBERS:
                continue
            if n.op == "component" and n.inputs[0].op in ("source", *OPAQUE) and self.iid(n.inputs[0]):
                out.add((n.inputs[0], n.params["i"]))
            elif n.op == "source" or n.op in OPAQUE:
                if n.dim and self.iid(n):
                    out |= {(n, i) for i in range(n.dim)}
                elif not (n.op == "source" and isinstance(n.params["law"], Discrete) and n.params["law"].is_point):
                    out.add((n, None))
            else:
                todo.extend(n.inputs)
        return out

    def _linked_pair(self, node):
        """Le plus grand ou le plus petit de deux lois normales liées ; None si ce n'en est pas."""
        from . import pairs
        moments = self._moments(RV("stack", node.inputs))
        return None if moments is None or moments[2] else pairs.law(moments[0], moments[1].real, node.params["k"] == 1)

    def _gaussian(self, node):
        moments = self._moments(node)
        if moments is None:
            return None
        mean, cov, is_complex = moments
        if node.dim:
            return VectorNormal(mean, cov, is_complex)
        return _gaussian_law(mean[0], cov[0, 0].real, is_complex)

    def _reduce(self, node):
        """Composantes indépendantes : on revient aux formules scalaires."""
        chain, x = [], node.inputs[0]
        if self.iid(x):
            return _repeat(self.law(x[0]), x.dim, node.params["agg"], node.params["k"])
        while x.op == "apply":
            chain.insert(0, x.params["f"])
            x = x.inputs[0]
        moments = self._moments(x)
        if moments is None:         # éléments de lois différentes, mais indépendants
            laws, agg, k = self._parts(RV("stack", [node.inputs[0][i] for i in range(node.inputs[0].dim)])), node.params["agg"], node.params["k"]
            if agg == "sum":
                return _fold(_add, laws)
            k = k if agg == "kth_largest" else len(laws) - k + 1
            if agg in ("kth_largest", "kth_smallest") and len(laws) * k <= 1024:
                return _order(laws, k)
            raise NotExact
        mean, cov, is_complex = moments
        var = np.diag(cov).real
        if np.abs(cov - np.diag(np.diag(cov))).max() > 1e-12 * var.max():
            raise NotExact

        def law(m, v):
            return reduce(lambda l, f: _apply(f, l), chain, _gaussian_law(m, v, is_complex))
        n, agg, k = len(mean), node.params["agg"], node.params["k"]
        if np.ptp(var) <= 1e-12 * var.max() and (mean == mean[0]).all():
            return _repeat(law(mean[0], var[0]), n, agg, k)
        if agg in ("kth_largest", "kth_smallest"):
            k = k if agg == "kth_largest" else n - k + 1
            if n * k <= 1024:
                return _order([law(m, v) for m, v in zip(mean, var)], k)
        elif agg == "sum":
            return _fold(_add, [law(m, v) for m, v in zip(mean, var)])
        raise NotExact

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
        for n in {n for _, seen in info for n in seen if not n.dim}:
            inner, _ = _reaches(n, env)
            if len(inner) <= size or not inner & dup:
                continue
            outer, _ = _reaches(node, {**env, n: 0})
            if not inner & outer:
                best, size = n, len(inner)
        if best is None:        # tirage commun impossible à isoler, par exemple x[0] + x[1]
            raise NotExact
        return best


def _gaussian_law(mean, var, is_complex):
    if var <= 0:
        if mean.imag:
            raise NotExact
        return Discrete.point(mean.real)
    return ComplexNormal(mean, var) if is_complex else Continuous.make_normal(float(mean), float(np.sqrt(var)))


def _mix(laws, weights):
    if all(isinstance(l, Discrete) for l in laws):
        return Discrete(np.concatenate([l.values for l in laws]),
                        np.concatenate([l.probs * w for l, w in zip(laws, weights)]))
    if len(laws) == 1:
        return laws[0]
    if any(isinstance(l, (Discrete, ComplexLaw)) for l in laws):
        raise NotExact    # masses ponctuelles + partie continue, ou mélange complexe
    cost = _cost(sum(l.cost for l in laws))
    return Continuous(lambda x: sum(w * l.F(x) for l, w in zip(laws, weights)),
                      min(l.lo for l in laws), max(l.hi for l in laws), cost=cost,
                      S=(lambda x: sum(w * l.S(x) for l, w in zip(laws, weights))) if all(l.S for l in laws) else None)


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
    if isinstance(l, Circle):
        if b or a < 0 and l.phases and l.phases % 2:
            raise NotExact
        return Circle(abs(a) * l.radius, l.phases)
    if isinstance(l, NoisyCircle):
        if b:
            raise NotExact
        return NoisyCircle(_affine(l.circle, a, 0), a * a * l.var)
    if l.family and l.family[0] == "ncx2" and a > 0 and b == 0:
        k, energy, v = l.family[1]
        return _noncentral(k, a * energy, a * v)
    if l.gamma and a > 0 and b == 0:
        return Continuous.make_gamma(l.gamma[0], a * l.gamma[1])
    if l.normal:
        return Continuous.make_normal(a * l.normal[0] + b, abs(a) * l.normal[1])
    if l.family and l.family[0] == "uniform":           # reste une loi uniforme
        lo, hi = sorted(a * v + b for v in l.family[1])
        return Continuous.from_scipy(stats.uniform(lo, hi - lo))
    F = (lambda x: l.F((x - b) / a)) if a > 0 else (lambda x: 1 - l.F((x - b) / a))
    lo, hi = sorted((a * l.lo + b, a * l.hi + b))
    known = l._mean is not None
    out = Continuous(F, lo, hi, mean=a * l._mean + b if known else None,
                     std=abs(a) * l._std if known else None, cost=l.cost,
                     S=(lambda x: l.F((x - b) / a)) if a < 0 else (lambda x: l.S((x - b) / a)) if l.S else None)
    terms = rules.terms_of(l)
    out.terms = terms and rules.scaled(terms, a, b)
    out.rough = l.rough
    return out


def _energy(l):
    """(K, E, v) si l est la somme de K termes |z|² de variance v et d'énergie moyenne E."""
    if getattr(l, "family", None) and l.family[0] == "ncx2":
        return l.family[1]
    if l.gamma and l.gamma[0] == int(l.gamma[0]):
        return int(l.gamma[0]), 0.0, l.gamma[1]
    return None


def _noncentral(k, energy, v):
    if energy / v > 1e8:          # scipy s'y perd ; la formule de Sankaran est juste à 10⁻⁸ près
        n, lam = 2 * k, 2 * energy / v
        h, p = 1 - 2 * (n + lam) * (n + 3 * lam) / (3 * (n + 2 * lam) ** 2), (n + 2 * lam) / (n + lam) ** 2
        m = (h - 1) * (1 - 3 * h)
        shift, wide, top = h * p * (h - 1 - (2 - h) * m * p / 2), h * math.sqrt(2 * p) * (1 + m * p / 2), v * (n + lam) / 2
        z = lambda x: (np.expm1(h * np.log(np.maximum(np.asarray(x, float), 1e-300) / top)) - shift) / wide
        return Continuous(lambda x: ndtr(z(x)), 0, np.inf, mean=top, std=v / 2 * math.sqrt(2 * (n + 2 * lam)), S=lambda x: ndtr(-z(x)), family=("ncx2", (k, energy, v)))
    d = stats.ncx2(2 * k, 2 * energy / v, scale=v / 2)
    return Continuous.from_scipy(d, ("ncx2", (k, energy, v)))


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
    if isinstance(b, (Circle, NoisyCircle)):
        a, b = b, a
    if isinstance(b, ComplexNormal) and b.mean == 0:
        if isinstance(a, Circle):
            return NoisyCircle(a, b.var)
        if isinstance(a, NoisyCircle):
            return NoisyCircle(a.circle, a.var + b.var)
    if isinstance(a, ComplexLaw):
        raise NotExact
    e, g = _energy(a), _energy(b)
    if e and g and np.isclose(e[2], g[2], rtol=1e-12) and (e[1] or g[1]):
        return _noncentral(e[0] + g[0], e[1] + g[1], e[2])
    if a.gamma and b.gamma and np.isclose(a.gamma[1], b.gamma[1], rtol=1e-12):
        return Continuous.make_gamma(a.gamma[0] + b.gamma[0], a.gamma[1])
    return _by_rule(rules.total, a, b)


def _mul(a, b):
    if isinstance(a, Discrete) and isinstance(b, Discrete):
        return _outer(np.multiply, a, b)
    if isinstance(b, Discrete):
        a, b = b, a
    if isinstance(a, Discrete) and len(a.values) <= MAX_CDF_COST:
        return _mix([_affine(b, v, 0) for v in a.values], a.probs)
    if isinstance(b, Circle):
        a, b = b, a
    if isinstance(a, Circle):
        if isinstance(b, Circle):
            finite = a.phases and b.phases
            return Circle(a.radius * b.radius, math.lcm(a.phases, b.phases) if finite else None)
        if isinstance(b, ComplexNormal) and b.mean == 0:
            # Une gaussienne circulaire centrée ne change pas de loi par rotation.
            return ComplexNormal(0, a.radius ** 2 * b.var)
    return _by_rule(rules.product, a, b)


def _fold(f, laws):
    # Regrouper d'abord les discrètes entre elles et les normales entre elles.
    groups = [[], [], []]
    for l in laws:
        groups[2 if isinstance(l, Discrete) else 0 if l.normal else 1].append(l)
    parts = [reduce(f, groups[0])] if groups[0] else []
    parts += groups[1]
    parts += [reduce(f, groups[2])] if groups[2] else []
    return reduce(f, parts)


def _far(op, a, b):
    """Poisson ou binomiale contre un nombre, loin dans la queue : la liste de valeurs s'arrête trop tôt."""
    count, x = (a, b) if b.is_point else (b, a)
    d = getattr(count, "whole", None)
    if d is None or not x.is_point:
        return None
    x = x.values[0]
    if op == "eq":
        p = float(d.pmf(x))
        return Discrete([1, 0], [p, 1 - p]) if 0 < p < 1e-12 else None
    at = np.floor(x) if (op == "gt") == (count is a) else np.ceil(x) - 1           # la dernière valeur du côté bas
    high, low = float(d.sf(at)), float(d.cdf(at))
    if min(high, low) > 1e-12:
        return None
    if high == 0 and at < d.support()[1]:
        high = 1e-300          # trop petit pour un nombre à virgule, mais possible
    return Discrete([1, 0], [high, low] if count is a else [low, high])


def _compare(op, a, b):
    if isinstance(a, Discrete) and isinstance(b, Discrete):
        return _far(op, a, b) or _outer(BINARY[op], a, b)
    if op == "eq":
        return Discrete.point(0)
    if isinstance(b, Discrete):
        p = float((a.sf(b.values) * b.probs).sum())
        if p < 1e-12 and (a.rough or not a.S) and b.values.min() < a.hi:       # 1 − F n'a plus de chiffre juste ici
            raise NotExact
    elif isinstance(a, Discrete):
        p = float((b.cdf(a.values) * a.probs).sum())
        if p < 1e-12 and b.rough and a.values.max() > b.lo:
            raise NotExact
    elif a.normal and b.normal:
        # Du côté de la queue : une chance sur 10^20 reste exacte.
        p = float(_add(b, _affine(a, -1, 0)).cdf(0))
    else:
        p = _beats(a, b)
    q = 1 - p
    if isinstance(b, Discrete) and b.is_point and isinstance(a, Continuous) and a.lo < b.values[0] < a.hi:
        p, q = max(p, 1e-300), q or float(a.cdf(b.values[0])) or 1e-300          # possible, donc jamais « 0 » ni « 1 » tout rond
    elif isinstance(a, Discrete) and a.is_point and b.lo < a.values[0] < b.hi:
        p, q = max(p, 1e-300), q or float(b.sf(a.values[0])) or 1e-300
    return Discrete([1, 0], [p, q])


_GAUSS = np.polynomial.legendre.leggauss(16)


def _beats(a, b):
    """P(A > B), A et B continues et indépendantes : l'intégrale de P(A > x) selon la loi de B, serrée dans les deux queues."""
    with np.errstate(divide="ignore"):
        bends = logit(b.cdf(np.array([a.lo, a.hi], float)))         # là où A commence et finit, la courbe a un coude
    ends = np.unique(np.concatenate([np.arange(-36, 37, 1.0), bends[np.abs(bends) < 36]]))
    half = np.diff(ends)[:, None] / 2
    t, w = (ends[:-1, None] + half * (1 + _GAUSS[0])).ravel(), (half * _GAUSS[1]).ravel()
    u = expit(t)
    w = w * u * expit(-t)
    return float(np.clip(a.sf(b.quantile(u)) @ w / w.sum(), 0, 1))


def _is_event(node):
    """Ce nœud ne vaut-il que 0 ou 1, à coup sûr ?"""
    if node.op in ("gt", "ge", "eq", "detect"):
        return True
    if node.op == "source":
        law = node.params["law"]
        return isinstance(law, Discrete) and bool(np.isin(law.values, (0, 1)).all())
    if node.op in ("kth", "mul"):
        return all(map(_is_event, node.inputs))
    if node.op == "sub":
        first = node.inputs[0]
        return first.op == "source" and isinstance(first.params["law"], Discrete) and list(first.params["law"].values) == [1] and _is_event(node.inputs[1])
    return False


def _compound(count, amount):
    """Somme d'un nombre aléatoire de tirages. Sans tirage, elle vaut 0 : la loi exacte n'existe ici que sans mélange de genres."""
    if not isinstance(count, Discrete):
        raise ValueError(COUNTS)
    if (count.values < 0).any() or (count.values != np.round(count.values)).any():
        raise ValueError(COUNTS)
    if isinstance(amount, ComplexLaw) or len(count.values) > MAX_CDF_COST or not isinstance(amount, Discrete) and count.values[0] == 0 and not count.is_point:
        raise NotExact
    return _mix([_repeat(amount, int(n), "sum", 1) if n else Discrete.point(0) for n in count.values], count.probs)


COUNTS = "Le nombre de fois doit être un entier : 0, 1, 2… Branche par exemple une loi de Poisson."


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
        return Continuous.make_gamma(1, l.var) if m == 0 else _noncentral(1, m * m, l.var)
    if f == "abs":
        return (Continuous.from_scipy(stats.rayleigh(scale=s), ("rayleigh", (l.var,))) if m == 0
                else Continuous.from_scipy(stats.rice(m / s, scale=s), ("rice", (m, l.var))))
    if f == "phase" and m == 0:
        return Continuous.from_scipy(stats.uniform(-np.pi, 2 * np.pi))
    raise NotExact


def _apply_circle(f, l):
    r = l.radius
    if f in ("abs", "abs2"):
        return Discrete.point(r if f == "abs" else r * r)
    if f == "square":
        return Circle(r * r, l.phases and l.phases // math.gcd(l.phases, 2)) if l.phases != 2 \
            else Discrete.point(r * r)
    if l.phases:
        return Discrete(FUNCTIONS[f](l.values), np.full(l.phases, 1 / l.phases))
    if f == "phase":
        return Continuous.from_scipy(stats.uniform(-np.pi, 2 * np.pi))
    return Continuous(lambda x: 0.5 + np.arcsin(np.clip(x / r, -1, 1)) / np.pi, -r, r,
                      mean=0.0, std=r / np.sqrt(2), family=("arcsine", (r,)))


def _apply_db(l):
    if l.cdf(0) > 0:
        raise ValueError(NOT_POSITIVE)
    if l.family and l.family[0] == "lognormal":
        return Continuous.make_normal(*(DB * v for v in l.family[1]))
    mean = std = None
    if l.gamma:
        from scipy.special import digamma, polygamma
        k, t = l.gamma
        mean, std = DB * (digamma(k) + np.log(t)), DB * np.sqrt(polygamma(1, k))

    def F(x):
        with np.errstate(all="ignore"):
            return l.F(10 ** (x / 10))
    with np.errstate(all="ignore"):
        lo, hi = (float(10 * np.log10(v)) for v in (max(l.lo, 0.0), l.hi))
    return Continuous(F, lo, hi, mean=mean, std=std, cost=l.cost)


def _apply(f, l):
    if isinstance(l, Discrete):
        return Discrete(_safe(FUNCTIONS[f], l.values), l.probs)
    if f == "db20":
        return _apply("db", _apply("abs2", l))
    if f == "db":
        return _apply_db(l)
    if isinstance(l, ComplexNormal):
        return _apply_complex(f, l)
    if isinstance(l, Circle):
        return _apply_circle(f, l)
    if isinstance(l, NoisyCircle):
        # Le bruit est invariant par rotation : le module ne dépend pas de la phase.
        if f in ("abs", "abs2"):
            return _apply_complex(f, ComplexNormal(l.circle.radius, l.var))
        raise NotExact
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
        if l.family and l.family[0] == "rayleigh":
            return Continuous.make_gamma(1, l.family[1][0])
        if l.family and l.family[0] == "nakagami":
            m, w = l.family[1]
            return Continuous.make_gamma(m, w / m)
        if l.family and l.family[0] == "rice":
            m, v = l.family[1]
            return _noncentral(1, m * m, v)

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
        mean = std = None
        if l.normal and l.normal[1] < 15:
            mu, v = l.normal[0], l.normal[1] ** 2
            mean = float(np.exp(mu + v / 2))
            std = mean * float(np.sqrt(np.expm1(v)))
        return Continuous(F, edge(np.exp, l.lo), edge(np.exp, l.hi), cost=l.cost, mean=mean, std=std,
                          family=("lognormal", l.normal) if l.normal else None)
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
        if isinstance(b, Continuous):
            return _over_continuous(a, b)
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
    if op == "convert":
        out = adc.law(laws[0], **node.params)
        if out is None:
            raise NotExact
        return out
    if op == "apply":
        return _apply(node.params["f"], laws[0])
    if op == "map":
        return _map(laws[0], **node.params)
    if op == "where":
        cond, a, b = laws
        if isinstance(cond, Continuous):
            return a
        p = float(cond.probs[cond.values != 0].sum())
        kept = [(l, w) for l, w in ((a, p), (b, 1 - p)) if w > 0]
        return _mix([l for l, _ in kept], [w for _, w in kept])
    raise NotExact


def _inverse(l):
    """Loi de 1/X. Si X change de signe, 1/X aussi : ses petites valeurs, de chaque côté de 0, partent à l'infini."""
    zero = float(l.cdf(0))

    def F(y):
        y = np.asarray(y, float)
        with np.errstate(divide="ignore"):
            back = 1 / np.where(y == 0, np.inf, y)
        return np.where(y < 0, zero - l.cdf(back), np.where(y == 0, zero, zero + l.sf(back)))

    def S(y):
        y = np.asarray(y, float)
        with np.errstate(divide="ignore"):
            back = 1 / np.where(y == 0, np.inf, y)
        return np.where(y > 0, l.cdf(back) - zero, np.where(y == 0, 1 - zero, 1 - zero + l.cdf(back)))
    if l.lo < 0 < l.hi and 0 < zero < 1:
        return Continuous(F, -np.inf, np.inf, S=S, cost=l.cost)
    lo, hi = (0.0 if np.isinf(v) else np.inf if v == 0 and l.lo >= 0 else -np.inf if v == 0 else 1 / v for v in (l.hi, l.lo))
    return Continuous(F, lo, hi, S=S, cost=l.cost)


def _over_continuous(a, b):
    """A / B, B continue : exact pour un nombre, un dé… ; sinon une intégrale sur les valeurs de B."""
    if isinstance(a, Discrete):
        if a.is_point and a.values[0] == 0:
            return a
        if len(a.values) > MAX_CDF_COST:
            raise NotExact
        turned = _inverse(b)
        return _mix([_affine(turned, v, 0) for v in a.values], a.probs)
    if not isinstance(a, Continuous):
        raise NotExact
    if a.gamma and b.gamma:
        (k, s), (m, t) = a.gamma, b.gamma
        r = s / t

        def share(x):
            x = np.maximum(np.asarray(x, float), 0)
            return np.where(np.isinf(x), 1.0, x / (np.where(np.isinf(x), 1, x) + r))
        return Continuous(lambda x: betainc(k, m, share(x)), 0, np.inf, S=lambda x: betainc(m, k, 1 - share(x)), family=("ratio", (k, m, r)),
                          mean=r * k / (m - 1) if m > 1 else np.nan, std=r * np.sqrt(k * (k + m - 1) / (m - 2)) / (m - 1) if m > 2 else np.nan)
    if a.normal and b.normal and a.normal[0] == b.normal[0] == 0:
        from scipy.stats import cauchy
        s = a.normal[1] / b.normal[1]
        d = cauchy(0, s)
        return Continuous(d.cdf, -np.inf, np.inf, mean=np.nan, std=np.nan, family=("cauchy", (s,)), S=d.sf)
    out = _by_integral("div", a, b)
    if out is None:
        raise NotExact
    return out


def _swap(node, old, new):
    """Le même calcul, où `new` prend la place de `old`."""
    done = {old: new}

    def go(n):
        if n not in done:
            inputs = [go(i) for i in n.inputs]
            done[n] = n if all(a is b for a, b in zip(inputs, n.inputs)) else RV(n.op, inputs, **n.params)
        return done[n]
    return go(node)


def _map(l, f, inverse=None):
    """`inverse` : (réciproque, f croissante ?) quand f est strictement monotone."""
    if isinstance(l, Discrete):
        return Discrete(_safe(f, l.values), l.probs)
    if inverse is None or not isinstance(l, Continuous):
        raise NotExact
    back, up = inverse
    ends = [float(f(np.array(v))) for v in (l.quantile(np.array(1e-15)), l.quantile(np.array(1 - 1e-15)))]
    return Continuous((lambda y: l.F(back(y))) if up else (lambda y: 1 - l.F(back(y))), min(ends), max(ends), cost=l.cost)


def _repeat(l, n, agg, k):
    if n == 1:
        return l
    if isinstance(l, IidVector):
        return IidVector(_repeat(l.component, n, agg, k), l.dim)
    if isinstance(l, VectorNormal):
        if agg not in ("sum", "mean"):
            raise NotExact
        a = 1 / n if agg == "mean" else 1
        return VectorNormal(n * a * l.mean, n * a * a * l.cov, l.is_complex)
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
            elif isinstance(l, Continuous) and _energy(l):
                k, energy, v = _energy(l)
                out = _noncentral(n * k, n * energy, v)
            elif isinstance(l, Continuous) and n <= len(rules.LETTERS):
                out = reduce(_add, [l] * n)
            elif isinstance(l, Continuous) and n <= MAX_REPEAT:
                out, power, m = None, l, n
                while m:                # 13 = 8 + 4 + 1 : quelques doublements suffisent
                    if m & 1:
                        out = power if out is None else _add(out, power)
                    m >>= 1
                    if m:
                        power = _add(power, power)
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
@lru_cache(512)
def _straight(node):
    """La loi d'un « n tirages » dont la formule est connue : un seul tirage au lieu de n, sinon None."""
    if node.op != "repeat" or node.dim or node.is_complex or node.params["n"] < 1000 or node.params["agg"] not in ("sum", "mean") and node.params["k"] != 1:
        return None
    try:
        return ExactSolver().law(node)
    except (NotExact, ValueError):
        return None


def _draw_cost(node, memo=None):
    memo = {} if memo is None else memo
    if node in memo:
        return 0
    memo[node] = True
    if node.op == "repeat":
        return 1 if _straight(node) else node.params["n"] * _draw_cost(node.inputs[0])
    if node.op == "compound":
        try:
            often = max(1.0, ExactSolver().law(node.inputs[0]).mean)
        except (NotExact, ValueError):
            often = 100
        return _draw_cost(node.inputs[0]) + int(often) * _draw_cost(node.inputs[1])
    if node.op == "made":
        return node.params["spec"].cost * (1 + sum(_draw_cost(i) for i in node.inputs))
    if node.op == "given":
        inner = {}
        return 2 * sum(_draw_cost(i, inner) for i in node.inputs)
    return (node.dim or 1) + sum(_draw_cost(i, memo) for i in node.inputs)


def _aggregate(x, agg, k):
    """Résume l'axe 1."""
    n = x.shape[1]
    if agg == "sum":
        return x.sum(1)
    if agg == "mean":
        return x.mean(1)
    if agg == "kth_largest":
        return np.partition(x, n - k, axis=1)[:, n - k]
    if agg == "kth_smallest":
        return np.partition(x, k - 1, axis=1)[:, k - 1]
    if agg == "sum_top":
        return np.partition(x, n - k, axis=1)[:, n - k:].sum(1)
    return np.partition(x, k - 1, axis=1)[:, :k].sum(1)


class Sampler:
    """Tire des échantillons conjoints : un nœud partagé n'est tiré qu'une fois."""

    def __init__(self, n, seed=None, parts=None):
        """`parts` : tirer en tant de séries indépendantes, chacune répartie au mieux entre les valeurs possibles.
        Les moyennes sont alors bien plus précises pour le même nombre de tirages."""
        self.n, self.cache, self.parts = int(n), {}, parts
        self.rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    def sample(self, node):
        if node not in self.cache:
            self.cache[node] = self._draw(node)
        return self.cache[node]

    def _draw(self, node):
        if node.op == "source":
            spread = _spread(node.params["law"], self.rng, self.n, self.parts) if self.parts else None
            return node.params["draw"](self.rng, self.n) if spread is None else spread
        if node.op == "repeat":
            law = _straight(node)
            return self._repeat(node) if law is None else law.quantile(self.rng.random(self.n))
        if node.op == "compound":
            return self._compound(node)
        if node.op == "made":
            return self._made(node)
        if node.op == "metric":
            return np.full(self.n, self._metric(node))
        if node.op == "given":
            return self._given(node)
        if node.op == "threshold":
            return np.full(self.n, self._threshold(node))
        if node.op == "versus":
            return np.full(self.n, self._versus(node))
        xs = [self.sample(i) for i in node.inputs]
        if node.op == "component":
            return xs[0][:, node.params["i"]]
        if node.op == "reduce":
            return _aggregate(xs[0], **node.params)
        if node.op == "stack":
            return np.concatenate([x if x.ndim == 2 else x[:, None] for x in xs], axis=1)
        if node.dim:
            xs = [x if x.ndim == 2 else x[:, None] for x in xs]
        if node.op == "detect":
            return self._detect(node, *xs)
        if node.op == "kth":
            k = node.params["k"]
            return np.partition(np.stack(np.broadcast_arrays(*xs)), len(xs) - k, axis=0)[len(xs) - k]
        if node.op == "apply":
            return _safe(FUNCTIONS[node.params["f"]], xs[0])
        if node.op == "convert":
            return adc.convert(xs[0], **node.params)
        if node.op == "map":
            return _safe(node.params["f"], xs[0])
        if node.op == "where":
            return np.where(xs[0] != 0, xs[1], xs[2])
        out = xs[0]
        for x in xs[1:]:
            out = _safe(BINARY[node.op], out, x)
        return out

    def _threshold(self, node):
        x, (p, side) = node.inputs[0], (node.params["p"], node.params["side"])
        try:
            return ExactSolver().law(x).quantile(_level(p, side))
        except NotExact:
            if self.n * min(p, 1 - p) < 20:
                raise ValueError(f"Probabilité trop faible pour une simulation : au moins {20 / self.n:.0e} "
                                 "ici, sauf si la loi de X est exacte.") from None
            return Samples(Sampler(self.n, self.rng).sample(x)).quantile(_level(p, side))

    def _metric(self, node):
        """Chaque loi est exacte si possible, sinon simulée."""
        n = max(self.n, 20_000)
        if node.detail is None or node.detail[0] < n:
            if (together := metrics.TOGETHER.get(node.params["kind"])):
                node.detail = n, together.draw(node.inputs, n, self.rng, node.params["options"])
                return node.detail[1]["value"]
            solver, sampler, laws = ExactSolver(), Sampler(n, self.rng), []
            for x in node.inputs:
                try:
                    laws.append(solver.law(x))
                except NotExact:
                    laws.append(Samples(np.broadcast_to(sampler.sample(x), n)))
            node.detail = n, metrics.compute(node.params["kind"], laws, node.params["options"])
        return node.detail[1]["value"]

    def _made(self, node):
        solver = ExactSolver()

        def law(i):
            try:
                return solver.law(node.inputs[i])
            except NotExact:
                return None
        return node.params["spec"].draw(lambda i, m: np.broadcast_to(Sampler(m, self.rng).sample(node.inputs[i]), m), law, self.n, self.rng)

    def _compound(self, node):
        count, amount = node.inputs
        times = self.sample(count)
        if (times < 0).any() or (times != np.round(times)).any():
            raise ValueError(COUNTS)
        times = times.astype(np.int64)
        total = int(times.sum())
        if total * _draw_cost(amount) > MAX_DRAWS:
            raise ValueError("Simulation trop lourde : réduis le nombre moyen de fois.")
        out = np.zeros(self.n, complex if node.is_complex else float)
        if total:
            x = np.broadcast_to(Sampler(total, self.rng).sample(amount), total)
            ends = np.cumsum(times)
            sums = np.concatenate([[0], np.cumsum(x)])
            out[:] = sums[ends] - sums[ends - times]
        return out

    def _versus(self, node):
        """Chaque loi est exacte si possible, sinon simulée ; le résultat est gardé, il coûte cher."""
        n = max(self.n, 20_000)
        if node.detail is None or node.detail[0] < n:
            if node.params["kind"] == "joint":
                options, s = node.params["options"], Sampler(min(n, max(2_000, MAX_DRAWS // max(_draw_cost(node), 1))), self.rng)
                a, b = (np.broadcast_to(s.sample(_seen(i, options["part"])), s.n) for i in node.inputs)
                node.detail = n, joint.look(a, b, **options)
                return node.detail[1]["value"]
            solver, sampler, laws = ExactSolver(), Sampler(n, self.rng), []
            for x in node.inputs:
                try:
                    if node.params["method"] == "simulation":
                        raise NotExact
                    laws.append(solver.law(x))
                except NotExact:
                    laws.append((ComplexSamples if x.is_complex else Samples)(sampler.sample(x)))
            node.detail = n, versus.compute(node.params["kind"], *laws, node.params["options"])[0]
        return node.detail[1]["value"]

    def _detect(self, node, x0, x1):
        pfa = node.params["pfa"]
        try:
            seuil = ExactSolver().law(node.inputs[0]).quantile(1 - pfa)
        except NotExact:
            if self.n * pfa < 20:
                raise ValueError(f"Fausse alarme trop faible pour une simulation : au moins {20 / self.n:.0e} "
                                 "ici, sauf si la branche H0 est exacte.") from None
            seuil = Samples(x0).quantile(1 - pfa)
        return (x1 > seuil).astype(float)

    def _given(self, node):
        """Rejet : on tire x et la condition ensemble, et on garde x quand elle est vraie."""
        x, cond = node.inputs
        cost, kept, found, drawn = _draw_cost(node), [], 0, 0
        while found < self.n:
            m = min(max(self.n, 100_000), max(10_000, 4_000_000 // cost))
            s = Sampler(m, self.rng)
            ok = s.sample(cond) != 0
            kept.append(np.broadcast_to(s.sample(x), m)[ok])
            found, drawn = found + len(kept[-1]), drawn + m
            if found < self.n and drawn * cost > MAX_DRAWS // 4 or drawn >= 1_000_000 and not found:
                raise ValueError(f"Condition trop rare pour une simulation : vraie {found} fois sur {drawn:.0e} tirages.")
        return np.concatenate(kept)[:self.n]

    def _repeat(self, node):
        n, agg, k = (node.params[p] for p in ("n", "agg", "k"))
        size = (node.dim,) if node.dim else ()
        out = np.empty((self.n, *size), complex if node.is_complex else float)
        step = max(1, min(self.n, 2_000_000 // (n * (node.dim or 1))))
        for i in range(0, self.n, step):
            m = min(step, self.n - i)
            x = Sampler(m * n, self.rng, self.parts if m >= 20_000 else None).sample(node.inputs[0]).reshape(m, n, *size)
            out[i:i + m] = _aggregate(x, agg, k)
        return out


def _spread(law, rng, n, parts):
    """n tirages en `parts` séries : dans chacune, une valeur par tranche de même probabilité, dans le désordre. None : loi sans raccourci."""
    size = n // parts
    if size < 50:
        return None
    if getattr(law, "normal", None):
        inverse = lambda u: law.normal[0] + law.normal[1] * ndtri(u)
    elif isinstance(law, Discrete):
        if law.is_point:
            return None
        edges = np.cumsum(law.probs)[:-1]
        inverse = lambda u: law.values[np.searchsorted(edges, u, side="right")]
    elif getattr(law, "gamma", None) and law.gamma[0] == 1:
        inverse = lambda u: -law.gamma[1] * np.log1p(-u)
    elif getattr(law, "family", None) and law.family[0] in ("uniform", "weibull", "rayleigh"):
        name, p = law.family
        inverse = {"uniform": lambda u: p[0] + (p[1] - p[0]) * u, "weibull": lambda u: p[1] * (-np.log1p(-u)) ** (1 / p[0]),
                   "rayleigh": lambda u: np.sqrt(-p[0] * np.log1p(-u))}[name]
    else:
        return None
    rank = rng.permuted(np.broadcast_to(np.arange(size, dtype=float), (parts, size)), axis=1).ravel()
    u = np.concatenate([(rank + rng.random(len(rank))) / size, rng.random(n - len(rank))])
    return inverse(np.clip(u, 1e-300, 1 - 1e-16))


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


def _stored(nodes):
    """Valeurs gardées par tirage : tous les nœuds atteints, vecteurs compris."""
    seen, todo = set(), list(nodes)
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            if n.op not in OPAQUE and n.op not in NUMBERS:
                todo.extend(n.inputs)
    return sum((n.dim or 1) * (1 + n.is_complex) for n in seen)


def evaluate(nodes, n_samples=DEFAULT_SAMPLES, seed=0, solver=None, each=None):
    """Loi de chaque nœud, ou l'exception `ValueError` qui l'empêche. `each(rang, loi)` : dès que chacune est prête."""
    solver, out, simulated = solver or ExactSolver(), {}, []
    nodes = list(nodes)
    each = each or (lambda i, law: None)
    for i, node in enumerate(nodes):
        solver.cases = 0
        try:
            out[node] = solver.law(node)
            each(i, out[node])
        except NotExact:
            simulated.append(node)
        except ValueError as e:
            out[node] = e
    for node in list(simulated):
        solver.cases = 0
        try:
            out[node] = solver.last_chance(node)
            simulated.remove(node)
            each(nodes.index(node), out[node])
        except (NotExact, ValueError):
            pass
    if simulated:
        n_samples = min(n_samples, max(2_000, MAX_STORED // _stored(simulated)))
    samplers = {}
    for node in simulated:
        n = min(n_samples, MAX_DRAWS // max(_draw_cost(node), 1))
        try:
            if n < 2_000:
                raise ValueError("Simulation trop lourde : réduis le nombre de tirages.")
            if n not in samplers:
                samplers[n] = Sampler(n, seed, PARTS)
            x = samplers[n].sample(node)
            out[node] = VectorSamples(x) if node.dim else ComplexSamples(x) if node.is_complex else Samples(np.broadcast_to(x, n), PARTS)
            each(nodes.index(node), out[node])
        except ValueError as e:
            out[node] = e
    return [out[node] for node in nodes]
