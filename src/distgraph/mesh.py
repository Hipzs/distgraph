"""Loi exacte de n'importe quel calcul dont les entrées partagent des tirages : max(X, X·Z), X/(X + Z), X² + X…

Le résultat est une fonction de quelques tirages de départ indépendants, les axes. On découpe l'espace de ces
tirages en cases, on calcule le résultat aux coins et au milieu de chaque case, et on additionne les
probabilités des cases où il est sous y. Là où la fonction saute ou plie, les cases sont recoupées.
Toutes les cases sont ensuite partagées en deux : les deux résultats doivent s'accorder, et leur écart sert à
corriger l'erreur. Sinon, None : le moteur simule.
"""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import expit

from .laws import Continuous, Discrete

END = 27.0                      # t = ln(F/(1 − F)) va de −27 à 27 : des queues de 10⁻¹²
STEPS = {1: (.1, .03), 2: (.25, .15), 3: (.7,)}          # taille des cases de départ, selon le nombre d'axes
MOST_CELLS = {1: 100_000, 2: 100_000, 3: 80_000}          # avant le dernier partage, qui en fait 2, 4 ou 8 fois plus
MOST_AXES, LEVELS = 3, 9
GAP = .15                       # écart entre deux points de la loi rendue, en ln(F/(1 − F))
SMALL = 1e-3                    # une probabilité plus petite n'est pas lue sur des cases
CLOSE = {1: 2e-3, 2: 2e-3, 3: 4e-3}                    # écart permis entre un découpage et le même deux fois plus fin ; une fois corrigé, l'erreur est bien plus petite


class _Axis:
    def __init__(self, law):
        self.law, self.whole = law, isinstance(law, Discrete)
        if not self.whole:          # lu sur une grille serrée, 10 à 100 fois plus vite qu'en inversant la loi à chaque point
            self.t = np.linspace(-END - 3, END + 3, 8001)
            self.x = np.maximum.accumulate(law.quantile(expit(self.t)))

    def values(self, t):
        return self.law.values[t.astype(int)] if self.whole else np.interp(t, self.t, self.x)


def solve(laws, f):
    """Loi de f(valeurs des axes), ou None. `f` reçoit un tableau par axe et rend un tableau."""
    axes = [_Axis(l) for l in laws]
    smooth = sum(not a.whole for a in axes)
    if not 1 <= smooth <= MOST_AXES or any(a.whole and len(a.law.values) > 200 for a in axes):
        return None
    for step in STEPS[smooth]:
        if (cut := _cut(axes, f, step, MOST_CELLS[smooth])) is None:
            return None
        once, twice = _boxes(axes, f, *cut), _boxes(axes, f, *_halves(axes, *cut))
        if once is None or twice is None:
            return None
        if once["event"] and twice["event"]:
            a, b = _chance(once), _chance(twice)
            p = b + (b - a) / 3
            if SMALL < p < 1 - SMALL and abs(a - b) < .03 * min(p, 1 - p, .05):
                return Discrete([1, 0], [p, 1 - p])
            continue
        if (points := _spots(twice)) is None:
            return None
        # L'erreur est divisée par 4 quand les cases sont deux fois plus petites : deux finesses suffisent pour en corriger l'essentiel.
        a, b = _read(once, points), _read(twice, points)
        if np.abs(expit(a) - expit(b)).max() < CLOSE[smooth]:
            return _law(points, b + np.clip((b - a) / 3, -.3, .3))
    return None


def _start(axes, step, most):
    """Les cases de départ : (bas, taille) par axe."""
    lows, sizes = [], []
    for k, a in enumerate(axes):
        if a.whole:
            lows.append(np.arange(len(a.law.values), dtype=float))
            sizes.append(np.zeros(len(a.law.values)))
        else:
            n = round(2 * END / step)
            lows.append(-END + (np.arange(n) + .137 * (k + 1)) * (2 * END / n))          # décalé : ni 0 exact, ni coins alignés
            sizes.append(np.full(n, 2 * END / n))
    count = np.prod([len(l) for l in lows])
    if count > 50 * most:
        return None
    grids = np.meshgrid(*lows, indexing="ij"), np.meshgrid(*sizes, indexing="ij")
    low, size = (np.stack([g.ravel() for g in gs]) for gs in grids)
    keep = _mass(axes, low, size) > 1e-12
    return (low[:, keep], size[:, keep]) if keep.sum() <= most else None


def _mass(axes, low, size):
    out = np.ones(low.shape[1])
    for a, l, s in zip(axes, low, size):
        out = out * (a.law.probs[l.astype(int)] if a.whole else np.where(l > 0, expit(-l) - expit(-l - s), expit(l + s) - expit(l)))
    return out


PROBES = (.23, .31, .37), (.71, .27, .64)          # deux points de plus dans la case : un saut peut se cacher entre les coins et le milieu


def _values(axes, f, low, size, probes=()):
    """Le résultat à chaque coin et au milieu des cases, ou None s'il n'est pas défini partout.
    Le dernier nombre rendu : l'écart le plus grand entre le résultat aux points `probes` et un plan."""
    free = [k for k, a in enumerate(axes) if not a.whole]

    def at(part):          # au même endroit de chaque case ; `part` entre 0 et 1, par axe
        out = f([a.values(l + s * p) for a, l, s, p in zip(axes, low, size, part)])
        return np.broadcast_to(np.asarray(out, float), low.shape[1:])
    corners = list(product((0, 1), repeat=len(free)))
    ends = np.stack([at([c[free.index(k)] if k in free else 0 for k in range(len(axes))]) for c in corners])
    middle = at([.5] * len(axes))
    if not np.isfinite(ends).all() or not np.isfinite(middle).all():
        return None
    slope = np.stack([sum(v if c[i] else -v for c, v in zip(corners, ends)) * 2 / len(corners) for i in range(len(free))])
    off = np.zeros(low.shape[1])
    for p in probes:
        part = [p[free.index(k)] if k in free else 0 for k in range(len(axes))]
        flat = ends.mean(axis=0) + sum(s * (p[i] - .5) for i, s in enumerate(slope))
        with np.errstate(invalid="ignore"):
            off = np.fmax(off, np.abs(at(part) - flat))
    return free, ends, middle, slope, bool(np.isin(ends, (0, 1)).all() and np.isin(middle, (0, 1)).all()), off


def _cut(axes, f, step, most):
    """Cases de départ, recoupées là où le résultat saute ou plie : (bas, taille)."""
    first = _start(axes, step, most)
    if first is None:
        return None
    (low, size), done = first, []
    used = low.shape[1]
    for level in range(LEVELS):
        found = _values(axes, f, low, size, PROBES)
        if found is None:
            return None
        _, ends, middle, slope, event, off = found
        reach = np.ptp(ends, axis=0)
        bent = reach > 0 if event else (np.abs(middle - ends.mean(axis=0)) > .1 * reach) | (reach > 1.8 * np.abs(slope).sum(axis=0)) | (off > .15 * reach + 1e-12 * np.abs(middle))
        bent = bent & (_mass(axes, low, size) > 1e-9)
        used += bent.sum() * (2 ** len(slope) - 1)
        if level == LEVELS - 1 or used > most or not bent.any():
            break
        done.append((low[:, ~bent], size[:, ~bent]))
        low, size = _halves(axes, low[:, bent], size[:, bent])
    done.append((low, size))
    return tuple(np.concatenate(part, axis=1) for part in zip(*done))


def _halves(axes, low, size):
    """Chaque case partagée en deux le long de chaque axe continu."""
    half = size / 2
    moves = product(*((0,) if a.whole else (0, 1) for a in axes))
    parts = [low + half * np.array(m)[:, None] for m in moves]
    return np.concatenate(parts, axis=1), np.concatenate([half] * len(parts), axis=1)


def _boxes(axes, f, low, size):
    """Le résultat vu comme un mélange de petites lois uniformes : centre, largeur, probabilité."""
    found = _values(axes, f, low, size)
    if found is None:
        return None
    free, ends, middle, slope, event, _ = found
    mass = _mass(axes, low, size)
    # Le milieu corrige la courbure ; la probabilité penche vers le centre de la loi.
    lean = sum(s * size[k] / 12 * (1 - 2 * expit(low[k] + size[k] / 2)) for s, k in zip(slope, free))
    centre = np.clip((ends.mean(axis=0) + 2 * middle) / 3 + lean, ends.min(axis=0), ends.max(axis=0))
    # Une case s'étale le long de l'axe qui compte le plus ; les autres axes la décalent en deux points de Gauss.
    steep = np.sort(np.abs(slope), axis=0)
    shifts = [sum(s * v for s, v in zip(side, steep[:-1])) / 12 ** .5 for side in product((-1, 1), repeat=len(free) - 1)]
    return {"centre": np.concatenate([centre + s for s in shifts]), "width": np.concatenate([steep[-1]] * len(shifts)),
            "mass": np.concatenate([mass] * len(shifts)) / (mass.sum() * len(shifts)), "event": event}


def _chance(cells):
    return float(np.clip(cells["centre"] @ cells["mass"], 0, 1))


def _spots(cells):
    """Les valeurs de y où lire la loi ; None si une valeur isolée porte une probabilité."""
    c, w, m = cells["centre"], cells["width"], cells["mass"]
    order = np.argsort(c)
    total = np.cumsum(m[order])
    typical = np.interp([.25, .75], total, c[order])
    size = float(typical[1] - typical[0])
    if size <= 0 or m[w <= 1e-11 * (np.abs(c) + size)].sum() > 1e-7:
        return None
    z = np.unique(np.interp(expit(np.linspace(-20, 20, 1201)), total, c[order]))
    z = z[np.concatenate([[True], np.diff(z) > 1e-9 * size])] if len(z) else z
    while 1 < len(z) < 600:          # beaucoup de cases au même endroit : on ajoute des points entre elles
        z = np.unique(np.concatenate([z, (z[1:] + z[:-1]) / 2]))
    return z if len(z) > 50 else None


def _read(cells, z):
    """ln(P(Y ≤ z) / P(Y > z)) : se corrige sans abîmer les queues."""
    c, m, n = cells["centre"], cells["mass"], len(z) + 1
    w = np.maximum(cells["width"], 1e-9 * (np.abs(c) + np.ptp(z)))
    left, right, dense, base = c - w / 2, c + w / 2, m / w, z[len(z) // 2]
    i, j = np.searchsorted(z, left), np.searchsorted(z, right)
    upto = lambda k, v: np.cumsum(np.bincount(k, v, n))[:-1]          # somme sur les cases déjà passées en chaque z
    after = lambda k, v: np.cumsum(np.bincount(k, v, n)[::-1])[::-1][1:]
    inside = lambda add, a, b, edge: np.abs((add(a, dense) - add(b, dense)) * (z - base) - (add(a, dense * (edge - base)) - add(b, dense * (edge - base))))
    F = upto(j, m) + inside(upto, i, j, left)
    S = after(i, m) + inside(after, j, i, right)
    return np.log(np.maximum(np.maximum.accumulate(F), 1e-15)) - np.log(np.maximum(np.maximum.accumulate(S[::-1])[::-1], 1e-15))


def _law(z, t):
    ok = np.abs(t) < 18
    z, t = z[ok], np.maximum.accumulate(t[ok])
    if len(z) < 50:
        return None
    near = np.searchsorted(t, np.arange(t[0], t[-1], GAP))          # des points trop serrés feraient trembler la densité
    near = np.unique(np.concatenate([near, [len(z) - 1]]))
    for _ in range(8):
        curve = PchipInterpolator(z[near], t[near])
        missed = np.flatnonzero(np.abs(expit(curve(z)) - expit(t)) > 2e-4)          # un coude ou un pic : là, il faut des points serrés
        if not len(missed):
            break
        near = np.union1d(near, missed[::2])
    first, last = z[0], z[-1]
    size = np.ptp(np.interp([-1, 1], t, z))

    def read(v, sign):
        v = np.asarray(v, float)
        out = expit(sign * curve(np.clip(v, first, last)))
        return np.where(v < first, float(sign < 0), np.where(v > last, float(sign > 0), out))
    # Une queue qui n'avance plus : la loi s'arrête là.
    stop = [abs(a - b) < 1e-4 * size for a, b in ((first, np.interp(-10, t, z)), (last, np.interp(10, t, z)))]
    lo, hi = (float(round(v / size, 6) * size) if s else end for v, s, end in ((first, stop[0], -np.inf), (last, stop[1], np.inf)))
    out = Continuous(lambda v: read(v, 1), min(lo, first), max(hi, last), S=lambda v: read(v, -1))
    out.rough = True
    return out
