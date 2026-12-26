"""Saturation et quantification : ce que fait un convertisseur analogique-numérique à un signal.

La plage [−A, A] est coupée en 2^bits tranches de largeur Δ. Chaque valeur devient le milieu de sa tranche ;
au-delà de la plage, elle reste bloquée sur la dernière. Sans `bits`, le signal est seulement écrêté à ±A.
Un complexe est converti partie par partie, comme par deux convertisseurs (voies I et Q).
"""
from __future__ import annotations

import math

import numpy as np

from .laws import Circle, ComplexLaw, ComplexNormal, Continuous, Discrete, NoisyCircle

MOST_BITS = 16
FINE = 512              # au-delà de ce nombre de tranches, l'erreur dans la plage vaut Δ²/12 à mieux que l'affichage
SCALES = np.geomspace(1 / 8, 8, 33)
EDGE = 1e-9             # une valeur posée sur une limite va dans la tranche du dessus


def step(full, bits):
    return 2 * full / 2 ** bits


def levels(full, bits):
    return (np.arange(2 ** bits) + .5) * step(full, bits) - full


def convert(x, full, bits=None):
    if np.iscomplexobj(x):
        return convert(x.real, full, bits) + 1j * convert(x.imag, full, bits)
    if bits is None:
        return np.clip(x, -full, full)
    d = step(full, bits)
    return (np.clip(np.floor(np.asarray(x) / d + EDGE), -2 ** (bits - 1), 2 ** (bits - 1) - 1) + .5) * d


def law(l, full, bits):
    """Loi exacte du signal converti, ou None."""
    if isinstance(l, Discrete):
        return Discrete(convert(l.values, full, bits), l.probs)
    if not isinstance(l, Continuous):
        return None
    if bits is None:        # une masse en ±A et une courbe entre les deux : seule la simulation sait la poursuivre
        return l if l.lo >= -full and l.hi <= full else None
    F = l.cdf(np.linspace(-full, full, 2 ** bits + 1)[1:-1])
    return Discrete(levels(full, bits), np.maximum(np.diff(F, prepend=0.0, append=1.0), 0))


def _beyond(l, full, bits):
    """(part hors plage, erreur quadratique au-delà de ±A) d'une loi continue."""
    half = step(full, bits) / 2 if bits else 0.0
    t, w = np.polynomial.legendre.leggauss(8)
    far_lo, far_hi = l.quantile(np.array([1e-12, 1 - 1e-12]))
    share = error = 0.0
    for G, far in ((lambda x: 1 - l.cdf(x), far_hi), (lambda x: l.cdf(-x), -far_lo)):
        p = float(G(np.array(full)))
        share += p
        error += half ** 2 * p
        if far > full and p > 0:
            e = full + (far - full) * np.linspace(0, 1, 65) ** 2      # serré près de la limite
            h = np.diff(e)[:, None] / 2
            x = e[:-1, None] + h + h * t
            error += float((h * w * 2 * (x - full + half) * G(x)).sum())
    return share, error


def _inside(l, full, bits):
    """Erreur quadratique à l'intérieur de la plage, tranche par tranche."""
    d = step(full, bits)
    if 2 ** bits > FINE:
        return d * d / 12 * float(l.cdf(full) - l.cdf(-full))
    t, w = np.polynomial.legendre.leggauss(6)
    e = np.linspace(-full, full, 2 ** bits + 1)
    F = l.cdf(e)
    x = levels(full, bits)[:, None] + d / 2 * t
    return float(d * d / 4 * (F[-1] - F[0]) - (d / 2 * w * 2 * (d / 2 * t) * (l.cdf(x) - F[:-1, None])).sum())


def _error(l, full, bits):
    """(part hors plage, erreur quadratique moyenne, puissance du signal) pour une valeur réelle."""
    if isinstance(l, Continuous):
        share, error = _beyond(l, full, bits)
        return share, max(error + (_inside(l, full, bits) if bits else 0.0), 0.0), l.mean ** 2 + l.std ** 2
    x, p = (l.values, l.probs) if isinstance(l, Discrete) else (l.samples, None)
    mean = (lambda v: float(v @ p)) if p is not None else (lambda v: float(np.mean(v)))
    return mean((np.abs(x) > full * (1 + EDGE)).astype(float)), mean((convert(x, full, bits) - x) ** 2), mean(x ** 2)


def _sides(l):
    """Les lois à convertir : la loi elle-même, ou les deux parties d'un complexe."""
    from .laws import Samples
    if isinstance(l, ComplexNormal):
        s = math.sqrt(l.var / 2)
        return [Continuous.make_normal(m, s) for m in (l.mean.real, l.mean.imag)]
    if isinstance(l, (Circle, NoisyCircle)):
        z = l.draw(np.random.default_rng(0), 100_000)
        return [Samples(z.real), Samples(z.imag)]
    if isinstance(l, ComplexLaw):
        return [Samples(l.samples.real), Samples(l.samples.imag)]
    return [l]


def _ratio(signal, noise):
    return 10 * math.log10(signal / noise) if noise > 0 and signal > 0 and math.isfinite(signal / noise) else None


def report(l, full, bits):
    """Ce que la conversion coûte au signal : part saturée, erreur, rapport signal sur erreur, et son évolution selon A."""
    sides = _sides(l)

    def total(full):
        parts = [_error(s, full, bits) for s in sides]
        return [p[0] for p in parts], sum(p[1] for p in parts), sum(p[2] for p in parts)
    shares, noise, signal = total(full)
    known = math.isfinite(noise) and math.isfinite(signal)
    out = {"full": full, "bits": bits, "step": step(full, bits) if bits else None, "clipped": float(np.mean(shares)), "complex": len(sides) > 1,
           "error": math.sqrt(noise) if known else None, "ratio": _ratio(signal, noise) if known else None, "scales": None}
    if bits and known and signal > 0:
        a = math.sqrt(signal / len(sides)) * SCALES
        r = [_ratio(signal, total(float(x))[1]) for x in a]
        if all(v is not None for v in r):
            out["scales"] = [a.tolist(), r]
            out["best"] = float(a[int(np.argmax(r))])
    return out
