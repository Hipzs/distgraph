"""Deux variables ensemble : à quel point elles sont liées, et comment l'une bouge avec l'autre.

À la différence de versus.py, tout se lit sur des tirages **conjoints** : X et Y issus du même dé sont liés.
"""
from __future__ import annotations

import math

import numpy as np

MEASURES = ("pearson", "spearman", "explained")
POINTS, BINS, FEW = 1500, 40, 40


def _ranks(x):
    _, at, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[at]


def _corr(x, y):
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1, 1))


def _follow(x, y):
    """Y moyen selon X : (part de la variance de Y expliquée par X, abscisses, moyennes)."""
    values, at, counts = np.unique(x, return_inverse=True, return_counts=True)
    n, total = len(x), y.var()
    if len(values) <= BINS:
        means = np.bincount(at, y) / counts
        left, used, xs, ys = ((y - means[at]) ** 2).sum(), len(values), values, means
    else:           # tranches de même effectif, une droite dans chacune
        order = np.argsort(x, kind="stable")
        left, used, xs, ys = 0.0, 0, [], []
        for part in np.array_split(order, BINS):
            u, v = x[part], y[part]
            u0, v0 = u.mean(), v.mean()
            spread = ((u - u0) ** 2).sum()
            slope = ((u - u0) * (v - v0)).sum() / spread if spread > 1e-20 * max(u0 * u0, 1e-300) * len(part) else 0.0
            left += ((v - v0 - slope * (u - u0)) ** 2).sum()
            used += 2
            xs.append(u0)
            ys.append(v0)
    share = 1 - left / max(n - used, 1) / (total * n / (n - 1))
    if len(values) > BINS:          # un lien net mais très courbé échappe aux tranches : on compare aussi chaque point à son voisin
        near = y[order]
        close = 1 - ((near[1:] - near[:-1]) ** 2).mean() / (2 * total)
        share = close if close > share + .005 else share
    return float(np.clip(share, 0, 1)), [float(v) for v in xs], [float(v) for v in ys]


def _corr_error(x, y, r):
    """Erreur type d'une corrélation, sans supposer les lois normales."""
    u, v = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    return float((u * v - r * (u * u + v * v) / 2).std() / math.sqrt(len(x)))


def look(x, y, measure, part):
    """Tout ce que montre le bloc, d'après des tirages conjoints."""
    for v, name in ((x, "X"), (y, "Y")):
        if v.std() <= 1e-12 * max(abs(v).max(), 1e-300):
            raise ValueError(f"{name} vaut toujours la même chose : elle ne peut pas dépendre de l'autre.")
    n = len(x)
    pearson, spearman = _corr(x, y), _corr(_ranks(x), _ranks(y))
    yx, xs, ys = _follow(x, y)
    xy, *_ = _follow(y, x)
    value = {"pearson": pearson, "spearman": spearman, "explained": yx}[measure]
    out = {"kind": "joint", "measure": measure, "part": part, "value": value, "pearson": pearson, "spearman": spearman, "explained": [yx, xy],
           "independent": False, "follow": [xs, ys],
           "stderr": 2 * math.sqrt(value * (1 - value) ** 2 / n) if measure == "explained" else _corr_error(x, y, value) if measure == "pearson" else _corr_error(_ranks(x), _ranks(y), value)}
    if len(np.unique(x)) <= FEW and len(np.unique(y)) <= FEW:           # une bulle par couple de valeurs
        pairs, counts = np.unique(np.stack([x, y], 1), axis=0, return_counts=True)
        out["cells"] = [[float(a), float(b), c / n] for (a, b), c in zip(pairs, counts)]
        ends = [x.min(), x.max(), y.min(), y.max()]
    else:
        ends = [*np.quantile(x, [.002, .998]), *np.quantile(y, [.002, .998])]
        a, b = x[:POINTS], y[:POINTS]
        ok = (a >= ends[0]) & (a <= ends[1]) & (b >= ends[2]) & (b <= ends[3])
        out["points"] = [a[ok].tolist(), b[ok].tolist()]
    out["box"] = [float(v) for v in ends]
    return out


def settle(detail, rho, form):
    """Remplace les mesures simulées par leurs valeurs exactes, quand le couple est gaussien (`rho`) ou indépendant (rho = 0)."""
    rho = float(np.clip(rho, -1, 1))
    exact = {"pearson": rho, "spearman": 6 / math.pi * math.asin(rho / 2), "explained": rho * rho}
    return {**detail, **exact, "explained": [rho * rho] * 2, "value": exact[detail["measure"]], "stderr": 0.0, **form}
