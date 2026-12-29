"""Lois obtenues par une seule intégrale, sur la valeur d'une variable continue S.

- `restrict` : S sachant qu'elle tombe dans des intervalles ;
- `weigh`    : S sachant un événement dont on connaît la probabilité pour chaque valeur de S ;
- `blend`    : une loi connue pour chaque valeur de S, moyennée selon la loi de S.

L'intégrale se fait en t = ln(F/(1−F)), qui étale les deux queues. Chaque fonction surveille son
erreur et rend None quand l'intégrale n'est pas assez précise : le moteur simule alors.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre
from scipy.interpolate import PchipInterpolator
from scipy.special import erfcx, expit, gammaln, log_ndtr, logit

from .laws import Continuous, Discrete, chance

N = 8
X, W = legendre.leggauss(N)
PROJECT = legendre.legvander(X, N - 1) * W[:, None] * (np.arange(N) + .5)         # valeurs aux nœuds -> coefficients
FEW = [0, 2, 5, 7]          # quatre des huit nœuds : une règle plus grossière, pour estimer l'erreur
W_FEW = np.zeros(N)
W_FEW[FEW] = np.linalg.solve(legendre.legvander(X[FEW], 3).T, [2, 0, 0, 0])
MOST = 5_000                # valeurs de S essayées au plus


def _spot(law, x):
    """t = ln(F/(1−F)), juste dans les deux queues."""
    with np.errstate(divide="ignore"):
        return np.log(law.cdf(x)) - np.log(law.sf(x))


def restrict(law, region):
    """Loi continue restreinte à une union d'intervalles, ou None si elle n'y tombe jamais."""
    parts = []
    for a, b in region:
        a, b = max(a, law.lo), min(b, law.hi)
        if a >= b:
            continue
        up = float(law.cdf(a)) > .5         # du côté droit, 1 − F garde ses chiffres
        G = (lambda x: -law.sf(x)) if up else law.cdf
        mass = float(G(b) - G(a))
        if mass > 0:
            parts.append((a, b, mass, G, float(G(a))))
    total = sum(p[2] for p in parts)
    if total <= 1e-290:
        inside = [(max(a, law.lo), min(b, law.hi)) for a, b in region if max(a, law.lo) < min(b, law.hi)]
        return _far(law, *inside[0]) if len(inside) == 1 else (None, 0.0)
    if total > 1 - 1e-13:
        return law, 1.0
    lo, hi = parts[0][0], parts[-1][1]
    if len(parts) == 1:
        if law.family and law.family[0] == "uniform":
            from scipy.stats import uniform
            return Continuous.from_scipy(uniform(lo, hi - lo)), total
        if law.gamma and law.gamma[0] == 1 and hi == np.inf:          # sans mémoire : l'attente repart de zéro
            m = law.gamma[1]
            return Continuous(lambda x: -np.expm1(-np.maximum(np.asarray(x, float) - lo, 0) / m), lo, np.inf, mean=lo + m, std=m, family=("later", (lo, m)),
                              S=lambda x: np.exp(-np.maximum(np.asarray(x, float) - lo, 0) / m)), total

    def F(x):
        x = np.asarray(x, float)
        return sum(G(np.clip(x, a, b)) - start for a, b, _, G, start in parts) / total

    def S(x):
        x = np.asarray(x, float)
        return sum(G(b) - G(np.clip(x, a, b)) for a, b, _, G, _ in parts) / total
    mean = std = None
    if len(parts) > 1:          # morceau par morceau : le trou au milieu brouille les intégrales
        each = [(restrict(law, [(a, b)])[0], m / total) for a, b, m, _, _ in parts]
        mean = sum(l.mean * w for l, w in each)
        mean = 0.0 if abs(mean) < 1e-13 * max(abs(l.mean) for l, _ in each) else mean
        std = max(sum((l.std ** 2 + (l.mean - mean) ** 2) * w for l, w in each), 0) ** .5
    return Continuous(F, lo, hi, mean=mean, std=std, S=S, cost=law.cost * len(parts)), total


def _far(law, a, b):
    """La même chose très loin dans la queue, où P(X > a) est trop petite pour un nombre ordinaire.
    On ne calcule que le rapport P(X > x) / P(X > a), qui reste lisible."""
    name, p = law.family or (None, None)
    if law.normal:
        mu, s = law.normal
        if b < mu:          # à gauche : le miroir de la droite
            out, mass = _far(law, 2 * mu - b, 2 * mu - a)
            return out and Continuous(lambda x: out.sf(2 * mu - np.asarray(x, float)), a, b, S=lambda x: out.cdf(2 * mu - np.asarray(x, float))), mass
        ln, ratio = _normal_tail(mu, s, a)
    elif law.gamma:
        k, m = law.gamma
        if a < 4 * m * (k + 10):
            return None, 0.0
        ln = float(-a / m + k * np.log(a / m) + np.log(_fraction(k, a / m)) - gammaln(k))
        ratio = lambda x: np.exp(-(x - a) / m + k * np.log(x / a)) * _fraction(k, x / m) / _fraction(k, a / m)
    elif name in ("weibull", "rayleigh"):
        k, m = p if name == "weibull" else (2.0, p[0] ** .5)
        ln = -(a / m) ** k
        ratio = lambda x: np.exp(ln * np.expm1(k * np.log1p((x - a) / a)))
    elif name == "lognormal":
        ln, inner = _normal_tail(*p, np.log(a))
        ratio = lambda x: inner(np.log(a) + np.log1p((x - a) / a))
    else:
        return None, 0.0
    if not np.isfinite(ln) or ln < -1e10:          # si loin que deux nombres voisins ne se distinguent plus
        return None, 0.0
    end = float(ratio(np.float64(b))) if np.isfinite(b) else 0.0
    if end >= 1:
        return None, 0.0

    def R(x):
        x = np.asarray(x, float)
        return ratio(np.where(x < a, a, np.minimum(x, b) if np.isfinite(b) else np.minimum(x, 1e200)))
    return Continuous(lambda x: (1 - R(x)) / (1 - end), a, b, S=lambda x: (R(x) - end) / (1 - end)), chance(ln + np.log1p(-end))


def _normal_tail(mu, s, a):
    """(ln P(X > a), x -> P(X > x) / P(X > a)) d'une loi normale, sans jamais écrire P(X > a)."""
    base = erfcx((a - mu) / s / 2 ** .5)
    return float(log_ndtr((mu - a) / s)), lambda x: np.exp(-(x - a) / s * ((x - mu) + (a - mu)) / s / 2) * erfcx((x - mu) / s / 2 ** .5) / base


def _fraction(k, z):
    """Γ(k, z) · e^z / z^k, par sa fraction continue ; z bien plus grand que k."""
    out = np.zeros_like(np.asarray(z, float))
    for i in range(60, 0, -1):
        out = i * (i - k) / (z + 2 * i + 1 - k - out)
    return 1 / (z + 1 - k - out)


def far_values(law, low, high):
    """Loi discrète sachant low ≤ X ≤ high (l'un des deux est infini), relue sur la loi entière : (loi, probabilité)."""
    first, last = law.whole.support()
    up = np.isfinite(low)
    start = max(low, first) if up else min(high, last)
    if up and start > last or not up and start < first:
        return None
    for n in (200, 20_000):
        v = start + (1 if up else -1) * np.arange(n, dtype=float)
        v = v[(v >= first) & (v <= last)]
        ln = law.whole.logpmf(v)
        top = ln.max()
        if len(v) < n or ln[-1] < top - 36:
            w = np.exp(ln - top)
            return (Discrete(v, w), chance(top + np.log(w.sum()))) if np.isfinite(top) else None
    return None


def weigh(law, chance):
    """(loi de S sachant l'événement, probabilité de l'événement), où chance(s) = P(événement | S = s)."""
    todo, done, tried = [(a, a + 1.0) for a in range(-32, 32)], [], 0
    while todo:
        ends = np.array(todo)
        half, mid = np.diff(ends)[:, 0] / 2, ends.mean(axis=1)
        t = mid[:, None] + half[:, None] * X
        tried += t.size
        if tried > MOST:
            return None
        g = np.array([chance(float(s)) for s in law.quantile(expit(t)).ravel()]).reshape(t.shape)
        c = (g * expit(t) * expit(-t)) @ PROJECT
        rough = (np.abs(c[:, -1]) + np.abs(c[:, -2])) * half > 1e-8
        done += [(a, b, *k) for (a, b), k in zip(ends[~rough], c[~rough])]
        todo = [p for a, b in ends[rough] for p in ((a, (a + b) / 2), ((a + b) / 2, b))]         # un coude ou un saut : on resserre
    done = np.array(sorted(done))
    a, half = done[:, 0], (done[:, 1] - done[:, 0]) / 2
    area = legendre.legint(done[:, 2:].T, lbnd=-1).T * half[:, None]          # aire depuis le bord gauche de chaque morceau
    mass = np.maximum(area.sum(axis=1), 0)
    before, total = np.concatenate([[0], np.cumsum(mass)[:-1]]), float(mass.sum())
    if total <= 1e-9:
        return None

    def F(x):
        t = np.clip(_spot(law, np.asarray(x, float)), -32, 32)
        i = np.clip(np.searchsorted(a, t, side="right") - 1, 0, len(a) - 1)
        inside = (legendre.legvander((t - a[i]) / half[i] - 1, N) * area[i]).sum(axis=-1)
        return np.clip((before[i] + inside) / total, 0, 1)
    return Continuous(F, law.lo, law.hi, cost=law.cost), total


def blend(law, given):
    """Loi de Y quand given(s) est la loi de Y sachant S = s."""
    for step in (1.0, .25):         # plus serré seulement s'il le faut : une loi uniforme fait des coudes
        out = _blend(law, given, step)
        if out is not None:
            return out
    return None


def _nodes(law, step, cuts=()):
    """(valeurs de S, poids fins, poids grossiers)."""
    ends = np.arange(-31, 31 + step, step)
    if len(cuts):
        spots = _spot(law, np.array(cuts, float))
        near = 2.0 ** -np.arange(1, 36)          # autour d'une division par 0, des pas de plus en plus petits
        ends = np.unique(np.concatenate([ends, *(np.concatenate([[s], s + near, s - near]) for s in spots[np.abs(spots) < 31])]))
    half = np.diff(ends)[:, None] / 2
    t = (ends[:-1, None] + half * (1 + X)).ravel()
    slope = expit(t) * expit(-t)
    fine, few = ((half * w).ravel() * slope for w in (W, W_FEW))
    return law.quantile(expit(t)), fine / fine.sum(), few / few.sum()


def _blend(law, given, step):
    s, fine, few = _nodes(law, step)
    laws = [given(float(v)) for v in s]
    if all(isinstance(l, Discrete) for l in laws):          # un événement : seule sa probabilité change
        if any(set(l.values) - {0.0, 1.0} for l in laws):
            return None
        p = np.array([l.mean for l in laws])
        return None if abs(p @ (fine - few)) > 1e-3 else Discrete([1, 0], [float(p @ fine), float((1 - p) @ fine)])
    if not all(isinstance(l, Continuous) for l in laws):
        return None
    some = expit(np.linspace(-27, 27, 31))
    return _table(np.concatenate([l.quantile(some) for l in laws[::12]]),
                  lambda z: (np.array([l.cdf(z) for l in laws]).T, np.array([l.sf(z) for l in laws]).T), fine, few, 1e-3,
                  min(l.lo for l in laws), max(l.hi for l in laws))


def combine(op, a, b):
    """Loi de A + B, A · B ou A / B, indépendantes : l'intégrale porte sur les valeurs de B."""
    if op != "div" and (a.cost > b.cost or a.cost == b.cost and _width(a, op) < _width(b, op)):
        a, b = b, a             # B : la plus resserrée, pour que l'intégrale reste douce
    if a.cost > 8:
        return None
    a = _quick(a)
    for step, most in ((1.0, 1e-4), (.25, 1e-3)):
        out = _combine(op, a, b, step, most)
        if out is not None:
            return out
    return None


def _quick(law):
    """La même loi, lue sur une table serrée quand sa répartition est lente à calculer (bêta, Student…)."""
    if law.normal or law.gamma or law.rough or law.family and law.family[0] == "uniform":
        return law
    x = np.unique(law.quantile(expit(np.linspace(-34, 34, 3001))))
    t = _spot(law, x)
    ok = np.isfinite(t)
    if ok.sum() < 1000:
        return law
    x, t = x[ok], np.maximum.accumulate(t[ok])
    curve = PchipInterpolator(x, t)

    def read(v, sign):
        v = np.asarray(v, float)
        return np.where(v < x[0], float(sign < 0), np.where(v > x[-1], float(sign > 0), expit(sign * curve(np.clip(v, x[0], x[-1])))))
    out = Continuous(lambda v: read(v, 1), law.lo, law.hi, S=lambda v: read(v, -1))
    out.quantile = law.quantile
    return out


def _width(law, op):
    q = law.quantile(np.array([.01, .5, .99]))
    return (q[2] - q[0]) / (1 if op == "add" else max(abs(q[1]), 1e-300))


def _combine(op, a, b, step, most):
    s, fine, few = _nodes(b, step, [0.0] if op != "add" and b.lo < 0 < b.hi else [])
    ok = s != 0
    s, fine, few = s[ok], fine[ok], few[ok]
    down = s < 0 if op != "add" else np.zeros(len(s), bool)
    back = {"add": np.subtract, "mul": np.divide, "div": np.multiply}[op]
    ahead = {"add": np.add, "mul": np.multiply, "div": np.divide}[op]

    def sides(z):
        x = back(z[:, None], s)
        F, S = a.cdf(x), a.sf(x)
        return (np.where(down, S, F), np.where(down, F, S)) if down.any() else (F, S)
    with np.errstate(all="ignore"):
        start = ahead(a.quantile(expit(np.linspace(-27, 27, 41)))[:, None], s[::8]).ravel()
        corners = ahead(*np.meshgrid([a.lo, a.hi], [b.lo, b.hi]))
    corners = np.where(np.isnan(corners), 0, corners)
    lo, hi = float(corners.min()), float(corners.max())
    if op == "div" and b.lo < 0 < b.hi:
        lo, hi = -np.inf, np.inf
    return _table(start, sides, fine, few, most, lo, hi, peak=op != "add" and lo < 0 < hi)


def _table(z, sides, fine, few, most, lo, hi, peak=False):
    """Lit la loi sur 1 200 points bien placés. `sides(z)` : P(Y ≤ z | s) et P(Y > z | s), une colonne par valeur de S.
    `peak` : la densité peut monter à l'infini en 0 (produit de deux lois qui changent de signe)."""
    def mixed(z):
        F, S = sides(z)
        if np.abs(F @ (fine - few)).max() > most:
            return None
        with np.errstate(divide="ignore"):
            return np.log(F @ fine) - np.log(S @ fine)
    z = np.unique(z[np.isfinite(z)])
    if len(z) > 500:
        z = z[np.linspace(0, len(z) - 1, 500).astype(int)]
    for even in (True, False):          # un premier passage place les points, le second calcule la table
        s = mixed(z)
        if s is None:
            return None
        ok = np.abs(s) < 29
        z, s = z[ok], s[ok]
        if len(z) < 9:
            return None
        if even:
            z = np.unique(np.interp(np.linspace(s[0], s[-1], 1201), np.maximum.accumulate(s), z))
            if peak:
                near = np.abs(z).max() * 2.0 ** -np.arange(0, 60, .5)
                z = np.unique(np.concatenate([z, -near, [0], near]))
                z = z[(z >= -np.abs(z).max()) & (z > lo) & (z < hi)]
    curve, left, right = PchipInterpolator(z, np.maximum.accumulate(s)), z[0], z[-1]

    def read(v, sign):
        v = np.asarray(v, float)
        out = expit(sign * curve(np.clip(v, left, right)))
        return np.where(v < left, float(sign < 0), np.where(v > right, float(sign > 0), out))
    out = Continuous(lambda v: read(v, 1), lo, hi, S=lambda v: read(v, -1))
    out.rough = True            # la table s'arrête vers 10^-12 : plus loin, le moteur préfère un tirage d'événements rares
    return out
