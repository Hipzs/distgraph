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
from scipy.special import expit, logit

from .laws import Continuous, Discrete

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
        return None, 0.0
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


def blend(law, given, cuts=()):
    """Loi de Y quand given(s) est la loi de Y sachant S = s. `cuts` : valeurs de S où elle change d'un coup."""
    for step in (1.0, .25):         # plus serré seulement s'il le faut : une loi uniforme fait des coudes
        out = _blend(law, given, cuts, step)
        if out is not None:
            return out
    return None


def _blend(law, given, cuts, step):
    ends = np.arange(-31, 31 + step, step)
    if len(cuts):
        spots = _spot(law, np.array(cuts, float))
        near = 2.0 ** -np.arange(1, 36)          # autour d'une division par 0, des pas de plus en plus petits
        ends = np.unique(np.concatenate([ends, *(np.concatenate([[s], s + near, s - near]) for s in spots[np.abs(spots) < 31])]))
    half = np.diff(ends)[:, None] / 2
    t = (ends[:-1, None] + half * (1 + X)).ravel()
    slope = expit(t) * expit(-t)
    fine, few = ((half * w).ravel() * slope for w in (W, W_FEW))
    fine, few = fine / fine.sum(), few / few.sum()
    laws = [given(float(s)) for s in law.quantile(expit(t))]
    if all(isinstance(l, Discrete) for l in laws):          # un événement : seule sa probabilité change
        if any(set(l.values) - {0.0, 1.0} for l in laws):
            return None
        p = np.array([l.mean for l in laws])
        return None if abs(p @ (fine - few)) > 1e-3 else Discrete([1, 0], [float(p @ fine), float((1 - p) @ fine)])
    if not all(isinstance(l, Continuous) for l in laws):
        return None

    def mixed(z):
        F, S = np.array([l.cdf(z) for l in laws]), np.array([l.sf(z) for l in laws])
        if np.abs((fine - few) @ F).max() > 1e-3:
            return None
        with np.errstate(divide="ignore"):
            return np.log(fine @ F) - np.log(fine @ S)
    some = expit(np.linspace(-27, 27, 31))
    z = np.unique(np.concatenate([l.quantile(some) for l in laws[::12]]))
    z = z[np.isfinite(z)]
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
    curve, lo, hi = PchipInterpolator(z, np.maximum.accumulate(s)), z[0], z[-1]

    def F(v):
        v = np.asarray(v, float)
        return np.where(v < lo, 0.0, np.where(v > hi, 1.0, expit(curve(np.clip(v, lo, hi)))))

    def S(v):
        v = np.asarray(v, float)
        return np.where(v < lo, 1.0, np.where(v > hi, 0.0, expit(-curve(np.clip(v, lo, hi)))))
    return Continuous(F, max(lo, min(l.lo for l in laws)), min(hi, max(l.hi for l in laws)), S=S)
