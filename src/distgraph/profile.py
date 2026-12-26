"""Tout sur une seule loi : densité, répartition, queue, quantiles, taux de risque et nombres clés (bloc « Scope d'une loi »)."""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from .laws import Discrete, Samples

CELLS, MOST, TAIL = 240, 1500, 1e-6
PARTS = ("abs", "real", "imag", "phase")
LEVELS = (.001, .01, .05, .25, .5, .75, .95, .99, .999)


def _num(x):
    return float(x) if x is not None and np.isfinite(x) else None


def _list(a):
    return [_num(v) for v in np.asarray(a, float)]


def _shape(m2, m3, m4):
    """(asymétrie, kurtosis) d'après les moments centrés."""
    return (m3 / m2 ** 1.5, m4 / m2 ** 2) if m2 > 0 else (None, None)


def _discrete(law):
    v, p = law.values, law.probs
    d = v - law.mean
    skew, kurt = _shape(p @ d ** 2, p @ d ** 3, p @ d ** 4)
    top = np.flatnonzero(p >= p.max() * (1 - 1e-9))
    out = {"skew": skew, "kurtosis": kurt, "entropy": float(-(p @ np.log2(p))), "mode": float(v[top[0]]) if len(top) == 1 else None, "support": [v[0], v[-1]]}
    c = np.minimum(np.cumsum(p), 1)
    above = np.cumsum(p[::-1])[::-1]             # P(X ≥ x)
    keep = (c > TAIL) & (above > TAIL)
    if keep.sum() > MOST:                        # trop de valeurs à dessiner : les plus probables
        keep &= p >= np.sort(p[keep])[-MOST]
    v, p, c, above = v[keep], p[keep], c[keep], above[keep]
    return out | {"sticks": True, "x": _list(v), "pdf": _list(p), "cdf": _list(c), "hazard": _list(p / above),
                  "tail": [_list(v), _list(above - p)]}


def _jumps(law, edges, mass):
    """Masses ponctuelles d'une répartition exacte : là où elle saute, aussi près qu'on regarde."""
    out = []
    for i in np.flatnonzero(mass > 2e-3):
        a, b = edges[i], edges[i + 1]
        for _ in range(45):
            m = (a + b) / 2
            fa, fm, fb = law.cdf(np.array([a, m, b]))
            a, b = (a, m) if fm - fa >= fb - fm else (m, b)
        jump = float(law.cdf(b) - law.cdf(a))
        if jump > 1e-3:
            x = round((a + b) / 2, 9) + 0.0
            if not out or abs(out[-1][0] - x) > 1e-7:
                out.append([x, jump])
    return out


def _moments(law):
    """Moments centrés 3 et 4 et entropie d'une loi continue exacte, par parties sur F ; None si la queue est trop lourde."""
    q = np.unique(law.quantile(expit(np.linspace(-27, 27, 221))))
    c, m, s = float(law.quantile(np.array(.5))), law.mean, law.std
    t, w = np.polynomial.legendre.leggauss(8)
    half = np.diff(q)[:, None] / 2
    y, w = (q[:-1, None] + half + half * t).ravel(), (half * w).ravel()
    F = law.cdf(y)
    cells, width = np.diff(F), np.diff(y)
    ok = (cells > 0) & (width > 0)
    entropy = float(-(cells[ok] @ np.log2(cells[ok] / width[ok])))
    if not (np.isfinite(m) and np.isfinite(s) and s > 0):
        return None, None, entropy
    g = np.where(y >= c, 1 - F, -F)
    m3, m4 = ((w @ (k * (y - m) ** (k - 1) * g)) + (c - m) ** k for k in (3, 4))
    edge = np.abs(q - m).max()
    return (m3 / s ** 3 if edge ** 3 * 2e-12 < 1e-2 * s ** 3 else None,
            m4 / s ** 4 if edge ** 4 * 2e-12 < 1e-2 * m4 else None, entropy)


def _peak(x, y, i):
    """Le sommet, entre les tranches : celui de la parabole qui passe par les trois plus hautes."""
    if not 0 < i < len(x) - 1:
        return x[i]
    a, b, c = y[i - 1:i + 2]
    return x[i] + (x[1] - x[0]) * (a - c) / (2 * (a - 2 * b + c)) if a - 2 * b + c < 0 else x[i]


def _spread(law, nature):
    simulated = isinstance(law, Samples)
    lo, hi = law.quantile(np.array([.0005, .9995]))
    if not hi > lo:
        lo, hi = lo - 1, hi + 1
    pad = (hi - lo) * .02
    if not simulated:                            # une loi bornée garde ses bords
        lo, hi = (law.lo if law.lo > lo - pad else lo), (law.hi if law.hi < hi + pad else hi)
    count = CELLS if not simulated else int(np.clip(len(law.samples) ** (1 / 3) * 2, 30, 120))
    e = np.linspace(lo, hi, count + 1)
    F = law.cdf(e)
    mass, width = np.diff(F), e[1] - e[0]
    atoms = []
    if nature == "mixed":
        if simulated:
            v, n = np.unique(law.samples, return_counts=True)
            share = n / n.sum()
            atoms = [[float(a), float(b)] for a, b in zip(v[(n > 1) & (share > 1e-3)], share[(n > 1) & (share > 1e-3)])][:60]
        else:
            ends = np.concatenate([[lo - width], e])      # le bord gauche peut porter une masse, comme max(X, 0)
            atoms = _jumps(law, ends, np.diff(law.cdf(ends)))
        for x, p in atoms:
            i = int(np.clip(np.searchsorted(e, x, side="left") - 1, 0, count - 1))
            if e[i] < x <= e[i + 1] + 1e-9:
                mass[i] = max(mass[i] - p, 0)
    if simulated:
        d = law.samples - law.mean
        m2, m3, m4 = (float(np.mean(d ** k)) for k in (2, 3, 4))
        skew, kurt = _shape(m2, m3, m4)
        cells = mass[mass > 0]
        entropy = float(-(cells @ np.log2(cells / width)))
    else:
        skew, kurt, entropy = _moments(law)
    mid, pdf = (e[1:] + e[:-1]) / 2, mass / width
    top = int(np.argmax(pdf))
    flat = np.count_nonzero(pdf > pdf.max() * .999) > count / 5
    left = 1 - F[:-1]                            # P(X > x) au début de chaque tranche
    with np.errstate(all="ignore"):
        hazard = np.where(left > (1e-9 if not simulated else 50 / len(law.samples)), pdf / np.maximum((left + 1 - F[1:]) / 2, 1e-300), np.nan)
    end = 1 - (TAIL if not simulated else 20 / len(law.samples))
    far = np.linspace(lo, max(float(law.quantile(np.array(end))), hi), 160)
    return {"sticks": False, "x": _list(mid), "pdf": _list(pdf), "atoms": atoms, "edges": _list(e), "cdf": _list(F), "hazard": _list(hazard), "tail": [_list(far), _list(np.maximum(1 - law.cdf(far), 0))],
            "skew": skew, "kurtosis": kurt, "entropy": None if nature == "mixed" else entropy, "mode": None if flat or atoms else _peak(mid, pdf, top),
            "support": [law.samples[0], law.samples[-1]] if simulated else [law.lo, law.hi]}


def profile(law, nature):
    levels = np.concatenate([[.001, .002, .005], np.arange(.01, 1, .01), [.995, .998, .999]])
    whole = isinstance(law, Discrete)
    if not whole and isinstance(law, Samples) and nature in ("discrete", "point"):       # simulée, mais discrète
        v, n = np.unique(law.samples, return_counts=True)
        shown = _discrete(Discrete(v, n / n.sum()))
    else:
        shown = _discrete(law) if whole else _spread(law, nature)
    q = law.quantile(np.array([.25, .5, .75]))
    out = {"exact": law.exact, "nature": nature, "mean": law.mean, "std": law.std, "median": q[1], "iqr": q[2] - q[0], **shown,
           "quantiles": [levels.tolist(), _list(law.quantile(levels))], "levels": [[p, _num(x)] for p, x in zip(LEVELS, law.quantile(np.array(LEVELS)))]}
    for k in ("mean", "std", "median", "iqr", "skew", "kurtosis", "entropy", "mode"):
        out[k] = _num(out[k])
    size = max(abs(out["std"] or 0), abs(out["iqr"] or 0))
    for k, scale in (("mean", size), ("median", size), ("mode", size), ("skew", 1)):      # -7e-17 veut dire 0
        if out[k] is not None and abs(out[k]) < 1e-10 * scale:
            out[k] = 0.0
    out["support"] = [_num(v) for v in out["support"]]
    return out
