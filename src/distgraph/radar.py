"""Radar et transmission : échos qui fluctuent (Swerling), seuil réglé sur les cases voisines (CFAR), erreurs de symboles."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaincinv, expit, gammainc, gammaincc, gammaincinv, ndtr

from . import metrics
from .engine import RV, _noncentral, constant
from .laws import Continuous, Discrete, Samples
from .metrics import chart, line, pct

TARGETS = {"none": "absente (bruit seul)", "0": "stable", "1": "Swerling 1", "2": "Swerling 2", "3": "Swerling 3", "4": "Swerling 4"}
MAX_PULSES = 256


def _slow(m, a, j):
    """Répartition de gamma(m, 1) + gamma(j, a), j valant 1 ou 2."""
    b = 1 - 1 / a

    def F(x):
        x = np.maximum(np.asarray(x, float), 0)
        with np.errstate(all="ignore"):
            i0 = np.exp(np.log(gammainc(m, b * x)) - m * math.log(b) - x / a)
            if j == 1:
                out = gammainc(m, x) - i0
            else:
                i1 = np.exp(np.log(gammainc(m + 1, b * x)) - (m + 1) * math.log(b) - x / a) * m
                out = gammainc(m, x) - (1 + x / a) * i0 + i1 / a
        return np.clip(np.nan_to_num(out), 0, 1)
    return F


def _echo(target, snr, n):
    """Loi de la somme des n puissances reçues, bruit de puissance 1."""
    family = ("echo", (target, n, snr))
    if target == "none" or snr <= 0:
        return Continuous.make_gamma(n, 1)
    if target == "0":
        return _noncentral(n, n * snr, 1)
    if target == "2":
        return Continuous.make_gamma(n, 1 + snr)
    mean = n * (1 + snr)
    if target == "4":
        a = 1 + snr / 2
        k = np.arange(n + 1)
        p = np.exp([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log1p(-1 / a) - (n - i) * math.log(a) for i in k])
        F = lambda x: np.tensordot(p, gammainc((n + k).reshape((-1,) + (1,) * np.ndim(x)), np.maximum(np.asarray(x, float), 0) / a), 1)
        return Continuous(F, 0, np.inf, mean=mean, std=math.sqrt(n * (1 + 2 * snr + snr * snr / 2)), family=family)
    j = {"1": 1, "3": 2}[target]
    a = 1 + n * snr / j
    std = math.sqrt(n - j + j * a * a) if n >= j else math.sqrt(1 + 2 * snr + snr * snr / 2)
    if n < j:           # Swerling 3, une impulsion : même loi que Swerling 4
        return _echo("4", snr, 1)
    if n == j:
        return Continuous.make_gamma(j, a)
    if a < 1.002:       # presque pas d'écho : les deux échelles se confondent
        s = std * std / mean
        return Continuous.make_gamma(mean / s, s)
    return Continuous(_slow(n - j, a, j), 0, np.inf, mean=mean, std=std, family=family)


def _amplitudes(target, snr, n, m, rng):
    """Puissance de l'écho à chaque impulsion : (m, n)."""
    size = (m, 1) if target in "13" else (m, n)
    p = rng.exponential(snr, size) if target in "12" else rng.gamma(2, snr / 2, size)
    return np.broadcast_to(p, (m, n))


def radar_echo(target="1", snr=10, pulses=1):
    """Puissance reçue, cumulée sur `pulses` impulsions, bruit de puissance 1. `snr` en dB, par impulsion.
    target : "none", "0" (stable), "1" à "4" (modèles de Swerling)."""
    target, n = str(target), int(pulses)
    if target not in TARGETS:
        raise ValueError("Cible : choisis none, 0, 1, 2, 3 ou 4.")
    if not 1 <= n <= MAX_PULSES:
        raise ValueError(f"Impulsions : entre 1 et {MAX_PULSES}.")
    if not -60 <= snr <= 80:
        raise ValueError("SNR : entre -60 et 80 dB.")
    s = 10 ** (float(snr) / 10)

    def draw(rng, size):
        if target == "none":
            return rng.gamma(n, 1, size)
        m = int(np.prod(size))
        if target == "0":
            return (rng.noncentral_chisquare(2 * n, 2 * n * s, m) / 2).reshape(size)
        e = _amplitudes(target, s, n, m, rng).sum(1)
        return (rng.noncentral_chisquare(2 * n, 2 * e) / 2).reshape(size)
    return RV("source", law=_echo(target, s, n), draw=draw)


def echo_report(target, snr, pulses, pfa):
    s, x = float(gammaincinv(pulses, 1 - pfa)), np.linspace(-15, 30, 61)
    pd = {t: np.array([1 - float(_echo(t, 10 ** (v / 10), pulses).cdf(np.array(s))) for v in x]) for t in "01234"}
    here = float(gammaincc(pulses, s)) if target == "none" else 1 - float(_echo(target, 10 ** (snr / 10), pulses).cdf(np.array(s)))
    miss = lambda t: lambda v: .9 - 1 + float(_echo(t, 10 ** (v / 10), pulses).cdf(np.array(s)))
    rows = [[TARGETS[t], next((float(brentq(miss(t), x[k - 1], x[k], xtol=1e-4)) for k in range(1, len(x)) if pd[t][k] >= .9), None)] for t in "01234"]
    return [{"stats": [["Détection Pd", pct(here)], ["Seuil", s], ["Fausse alarme", pct(pfa)]]},
            {"title": f"Pd selon le SNR, {pulses} impulsion{'s' if pulses > 1 else ''}"},
            chart([line(x, pd[t], TARGETS[t], bold=t == target) for t in "01234"], "SNR par impulsion (dB)", unit="%", marks=[[snr, "ici"]]),
            {"title": "SNR nécessaire pour Pd = 90 %"}, {"table": {"head": ["Cible", "SNR (dB)"], "rows": rows}},
            {"text": "1 et 3 : l'écho change d'un passage à l'autre, les impulsions d'un même passage se ressemblent. 2 et 4 : il change à chaque impulsion. "
                     "3 et 4 : un gros réflecteur domine. Pour comparer au bruit, ajoute un deuxième bloc avec la cible « absente », et un « Test de détection (Pfa, Pd) »."}]


# --- seuil qui suit le bruit -------------------------------------------------------------
_T, _W = np.polynomial.legendre.leggauss(8)
_T = (np.arange(-36, 36)[:, None] + (1 + _T) / 2).ravel()
_W = np.tile(_W / 2, 72) * expit(_T) * expit(-_T)
_U = expit(_T)


def _noise_guess(way, N, n):
    """Quantiles de l'estimation du bruit, par case et par impulsion."""
    if way == "ca":
        return gammaincinv(N * n, _U) / N
    if way in ("go", "so"):
        half = N // 2
        return gammaincinv(half * n, np.sqrt(_U) if way == "go" else -np.expm1(np.log1p(-_U) / 2)) / half
    k = max(1, round(.75 * N))
    return gammaincinv(n, betaincinv(k, N - k + 1, _U))


def cfar(way="ca", cells=16, pfa=1e-4, target="1", snr=15., pulses=1):
    if way in ("go", "so") and cells % 2:
        raise ValueError("Pour comparer deux moitiés, il faut un nombre pair de cases.")
    if not 1 <= pulses <= MAX_PULSES or not -60 <= snr <= 80:
        raise ValueError("Impulsions entre 1 et 256, SNR entre -60 et 80 dB.")
    u = _noise_guess(way, cells, pulses)
    false = lambda a: float(gammaincc(pulses, a * u) @ _W)
    if false(1e12) > pfa:
        raise ValueError("Fausse alarme trop faible pour si peu de cases : prends-en davantage.")
    a = math.exp(brentq(lambda g: math.log(max(false(math.exp(g)), 1e-300) / pfa), -20, 27))
    fixed = float(gammaincinv(pulses, 1 - pfa))
    hit = lambda v: float((1 - _echo(target, 10 ** (v / 10), pulses).cdf(a * u)) @ _W)
    ideal = lambda v: 1 - float(_echo(target, 10 ** (v / 10), pulses).cdf(np.array(fixed)))
    pd, x = hit(snr), np.linspace(-5, 35, 41)
    try:
        loss = snr - brentq(lambda v: ideal(v) - pd, -40, snr + 1e-6)
    except ValueError:
        loss = None
    name = {"ca": "la moyenne des cases", "go": "la plus forte des deux moitiés", "so": "la plus faible des deux moitiés", "os": f"la {max(1, round(.75 * cells))}e plus petite case"}[way]
    return pd, [
        {"stats": [["Détection Pd", pct(pd)], ["Perte (dB)", loss], ["Multiplicateur", a]]},
        {"text": f"Le seuil vaut {metrics._num(a)} fois {name}. La fausse alarme reste à {metrics._num(pfa)} quel que soit le niveau du bruit. "
                 f"Le prix : {'une détection un peu plus faible' if loss is None else metrics._num(loss) + ' dB de SNR en plus'} que si on connaissait le bruit."},
        chart([line(x, [hit(v) for v in x], "seuil adaptatif"), line(x, [ideal(v) for v in x], "bruit connu", dash=True)], "SNR (dB)", unit="%", marks=[[snr, "ici"]]),
        {"text": "Bruit gaussien, mêmes conditions dans toutes les cases. Près d'une côte ou d'une autre cible, « plus forte moitié » et « case de rang k » résistent mieux que la moyenne."}]


def adaptive_threshold(way="ca", cells=16, pfa=1e-4, target="1", snr=15, pulses=1):
    """Probabilité de détection quand le seuil suit le bruit des cases voisines (CFAR) : way "ca", "go", "so" ou "os"."""
    if way not in ("ca", "go", "so", "os"):
        raise ValueError('CFAR : choisis "ca", "go", "so" ou "os".')
    return RV("metric", (), kind="cfar", options=dict(way=way, cells=int(cells), pfa=float(pfa), target=str(target), snr=float(snr), pulses=int(pulses)))


# --- erreurs de symboles -------------------------------------------------------------------
SCHEMES = {"bpsk": ("BPSK", 2), "qpsk": ("QPSK", 4), "8psk": ("8-PSK", 8), "16psk": ("16-PSK", 16), "16qam": ("16-QAM", 16), "64qam": ("64-QAM", 64), "256qam": ("256-QAM", 256)}
_A, _AW = np.polynomial.legendre.leggauss(48)


def symbol_error_rate(scheme, g):
    """Part de symboles mal reçus, pour un rapport Es/N0 = g (pas en dB), bruit gaussien."""
    g = np.asarray(g, float)
    M = SCHEMES[scheme][1]
    if scheme == "bpsk":
        return ndtr(-np.sqrt(2 * g))
    if scheme == "qpsk" or scheme.endswith("qam"):
        p = 2 * (1 - 1 / math.sqrt(M)) * ndtr(-np.sqrt(3 * g / (M - 1)))
        return p * (2 - p)
    top = (M - 1) * math.pi / M
    th = top * (1 + _A) / 2
    return np.exp(-g[..., None] * math.sin(math.pi / M) ** 2 / np.sin(th) ** 2) @ _AW * top / 2 / math.pi


def symbols(law, scheme="qpsk", per="symbol"):
    bits = math.log2(SCHEMES[scheme][1])
    gain = lambda s: 1 if per == "symbol" else math.log2(SCHEMES[s][1])
    if isinstance(law, Discrete):
        v, w = law.values, law.probs
    elif isinstance(law, Samples):
        v, w = law.samples, np.full(len(law.samples), 1 / len(law.samples))
    else:
        v, w = law.quantile(_U), _W
    if np.max(np.abs(v)) > 400:
        raise ValueError("Le SNR attendu est en décibels : ces valeurs sont trop grandes.")
    rate = lambda s, d: float(symbol_error_rate(s, gain(s) * 10 ** ((v + d) / 10)) @ w)
    out = rate(scheme, 0)
    middle = spread = float(10 * np.log10(10 ** (v / 10) @ w))          # la puissance moyenne, en dB : c'est l'usage
    x = np.arange(-2, 31.5, 1.5)
    rows = []
    for s, (name, M) in SCHEMES.items():
        try:
            need = middle + brentq(lambda d: math.log(max(rate(s, d), 1e-300) / 1e-3), -60, 80, xtol=1e-3)
        except ValueError:
            need = None
        rows.append([name, pct(rate(s, 0)), need])
    ref = "Es/N0" if per == "symbol" else "Eb/N0"
    return out, [
        {"stats": [["Symboles faux", pct(out)], ["Bits faux (environ)", pct(out / bits) if out < .3 or bits == 1 else None], ["Bits par symbole", int(bits)]]},
        {"text": f"Soit un symbole faux sur {metrics._num(1 / out)}." if out > 0 else "Aucune erreur mesurable."},
        {"title": f"Erreurs selon le SNR ({ref})"},
        chart([line(x, [max(rate(s, d - spread), 1e-9) for d in x], name, bold=s == scheme) for s, (name, _) in SCHEMES.items() if s in ("bpsk", "qpsk", "8psk", "16qam", "64qam", "256qam")],
              f"{ref} moyen (dB)", logy=True, marks=[[middle, "ici"]]),
        {"table": {"head": ["Modulation", "Ici", "dB pour 1 sur 1 000"], "rows": rows}},
        {"text": "Pour un canal qui fluctue, branche la loi du SNR en dB : le taux d'erreur est alors la moyenne sur ses variations."}]


def symbol_errors(snr, scheme="qpsk", per="symbol"):
    """Taux de symboles faux ; snr en dB : un nombre, ou une variable aléatoire pour un canal qui fluctue."""
    if scheme not in SCHEMES or per not in ("symbol", "bit"):
        raise ValueError(f"Modulation : choisis {', '.join(SCHEMES)}.")
    return RV("metric", (snr if isinstance(snr, RV) else constant(snr),), kind="symbols", options=dict(scheme=scheme, per=per))


metrics.KINDS |= {"cfar": cfar, "symbols": symbols}
