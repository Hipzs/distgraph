"""Loi exacte de n'importe quel calcul dont les entrées partagent des tirages : max(X, X·Z), X/(X + Z), X² + X…

Le résultat est une fonction de quelques tirages de départ indépendants, les axes. On découpe l'espace de ces
tirages en cases, on calcule le résultat aux coins et au milieu de chaque case, et on additionne les
probabilités des cases où il est sous y. Là où la fonction saute ou plie, les cases sont recoupées.
Deux découpages de finesses différentes doivent s'accorder ; sinon, None : le moteur simule.
"""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import expit

from .laws import Continuous, Discrete

END = 27.0                      # t = ln(F/(1 − F)) va de −27 à 27 : des queues de 10⁻¹²
STEPS = {1: (.1, .05, .02), 2: (.5, .25, .125), 3: (1.5, 1.0, .75)}          # taille des cases, selon le nombre d'axes
MOST_CELLS, MOST_AXES, LEVELS = 400_000, 3, 9
CLOSE = 1e-3                    # écart permis entre deux découpages


class _Axis:
    def __init__(self, law):
        self.law, self.whole = law, isinstance(law, Discrete)
        self.known = {}

    def values(self, t):
        if self.whole:
            return self.law.values[t.astype(int)]
        spots, back = np.unique(t, return_inverse=True)
        return self.law.quantile(expit(spots))[back.reshape(t.shape)]


def solve(laws, f):
    """Loi de f(valeurs des axes), ou None. `f` reçoit un tableau par axe et rend un tableau."""
    axes = [_Axis(l) for l in laws]
    smooth = sum(not a.whole for a in axes)
    if not 1 <= smooth <= MOST_AXES or any(a.whole and len(a.law.values) > 200 for a in axes):
        return None
    before = None
    for step in STEPS[smooth]:
        cells = _cells(axes, f, step)
        if cells is None:
            return None
        now = _chance(cells) if cells["event"] else _curve(cells)
        if now is None:
            return None
        if before is not None:
            if cells["event"]:
                if abs(now - before) < 1e-4:
                    return Discrete([1, 0], [now, 1 - now])
            else:
                z, F, S = now
                if np.abs(F - np.interp(z, before[0], before[1])).max() < CLOSE:
                    return _law(z, F, S)
        before = now
    return None


def _start(axes, step):
    """Les cases de départ : (bas, taille) par axe."""
    lows, sizes = [], []
    for a in axes:
        if a.whole:
            lows.append(np.arange(len(a.law.values), dtype=float))
            sizes.append(np.zeros(len(a.law.values)))
        else:
            n = round(2 * END / step)
            lows.append(-END + np.arange(n) * (2 * END / n))
            sizes.append(np.full(n, 2 * END / n))
    count = np.prod([len(l) for l in lows])
    if count > 20 * MOST_CELLS:
        return None
    grids = np.meshgrid(*lows, indexing="ij"), np.meshgrid(*sizes, indexing="ij")
    low, size = (np.stack([g.ravel() for g in gs]) for gs in grids)
    keep = _mass(axes, low, size) > 1e-14
    return low[:, keep], size[:, keep]


def _mass(axes, low, size):
    out = np.ones(low.shape[1])
    for a, l, s in zip(axes, low, size):
        out = out * (a.law.probs[l.astype(int)] if a.whole else np.where(l > 0, expit(-l) - expit(-l - s), expit(l + s) - expit(l)))
    return out


def _cells(axes, f, step):
    """Cases avec leur probabilité, le centre et la largeur des valeurs qu'y prend le résultat."""
    first = _start(axes, step)
    if first is None or first[0].shape[1] > MOST_CELLS:
        return None
    (low, size), done, used, event = first, [], 0, False
    free = [k for k, a in enumerate(axes) if not a.whole]

    def at(part):          # le résultat au même endroit de chaque case ; `part` entre 0 et 1, par axe
        out = f([a.values(l + s * p) for a, l, s, p in zip(axes, low, size, part)])
        return np.broadcast_to(np.asarray(out, float), low.shape[1:])
    for level in range(LEVELS):
        used += low.shape[1]
        corner = {c: at([c[free.index(k)] if k in free else 0 for k in range(len(axes))]) for c in product((0, 1), repeat=len(free))}
        middle = at([.5] * len(axes))
        if not np.isfinite(middle).all() or not all(np.isfinite(v).all() for v in corner.values()):
            return None
        ends = np.stack(list(corner.values()))
        if level == 0:
            event = bool(np.isin(ends, (0, 1)).all() and np.isin(middle, (0, 1)).all())
        mean, mass = ends.mean(axis=0), _mass(axes, low, size)
        slope = np.stack([sum(v if c[i] else -v for c, v in corner.items()) * 2 / len(corner) for i in range(len(free))])
        spread = np.sqrt((slope ** 2).sum(axis=0))
        reach = np.ptp(ends, axis=0)
        bent = (np.abs(middle - mean) > .1 * np.maximum(spread, reach)) | (reach > 1.8 * np.abs(slope).sum(axis=0))
        bent |= event & (reach > 0)
        bent &= mass > 1e-9
        if level == LEVELS - 1 or used + bent.sum() * 2 ** len(free) > MOST_CELLS:
            bent[:] = False
        # Le milieu corrige la courbure ; la probabilité penche vers le centre de la loi.
        lean = sum(s * size[k] / 12 * (1 - 2 * expit(low[k] + size[k] / 2)) for s, k in zip(slope, free))
        centre = np.clip((mean + 2 * middle) / 3 + lean, ends.min(axis=0), np.maximum(ends.max(axis=0), ends.min(axis=0)))
        done.append(np.stack([centre, np.maximum(spread, 0), mass])[:, ~bent])
        if not bent.any():
            break
        low, size = low[:, bent], size[:, bent] / 2
        low = np.concatenate([low + size * np.array([p[free.index(k)] if k in free else 0 for k in range(len(axes))])[:, None] for p in product((0, 1), repeat=len(free))], axis=1)
        size = np.concatenate([size] * 2 ** len(free), axis=1)
    centre, width, mass = np.concatenate(done, axis=1)
    return {"centre": centre, "width": width, "mass": mass / mass.sum(), "event": event}


def _chance(cells):
    return float(np.clip(cells["centre"] @ cells["mass"], 0, 1))


def _curve(cells):
    """(y, P(Y ≤ y), P(Y > y)) en des points bien répartis ; None si une valeur isolée porte une probabilité."""
    c, w, m = cells["centre"], cells["width"], cells["mass"]
    order = np.argsort(c)
    total = np.cumsum(m[order])
    typical = np.interp([.25, .75], total, c[order])
    size = float(typical[1] - typical[0])
    if size <= 0 or m[w <= 1e-11 * (np.abs(c) + size)].sum() > 1e-7:
        return None
    w = np.maximum(w, 1e-8 * (np.abs(c) + size))
    z = np.unique(np.interp(expit(np.linspace(-20, 20, 1201)), total, c[order]))
    if len(z) < 50:
        return None
    left, right, dense = c - w / 2, c + w / 2, m / w

    def below(a, b, z):          # Σ masse des cases passées, et la part entamée des autres
        i, j = np.argsort(a), np.argsort(b)
        opened, closed = np.searchsorted(a[i], z, side="right"), np.searchsorted(b[j], z, side="right")
        add = lambda v: np.concatenate([[0], np.cumsum(v)])
        base = z[len(z) // 2]
        return add(m[j])[closed] + (add(dense[i])[opened] - add(dense[j])[closed]) * (z - base) - (add((dense * (a - base))[i])[opened] - add((dense * (a - base))[j])[closed])
    F = np.clip(below(left, right, z), 0, 1)
    S = np.clip(below(-right, -left, -z[::-1])[::-1], 0, 1)
    return z, np.maximum.accumulate(F), np.maximum.accumulate(S[::-1])[::-1]


def _law(z, F, S):
    with np.errstate(divide="ignore"):
        t = np.log(F) - np.log(S)
    ok = np.abs(t) < 18
    z, t = z[ok], np.maximum.accumulate(t[ok])
    if len(z) < 50:
        return None
    curve, first, last = PchipInterpolator(z, t), z[0], z[-1]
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
