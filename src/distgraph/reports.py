"""Ce qu'on explique d'un bloc dont le résultat est une loi : rebut et Cpk, indice β, fiabilité d'un système, pertes.

Chaque fonction reçoit les lois des entrées, celle du résultat, et les réglages du bloc. Voir metrics.py pour la forme d'un rapport.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtri

from .laws import Discrete, Samples
from .metrics import FEW, _num, _share, chart, clean, curve, line, pct, span, tail_mean


def tidy(x):
    """Rapport prêt à partir en JSON."""
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [tidy(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return clean(x)
    return int(x) if isinstance(x, np.integer) else x


def tolerance(laws, out, low, high, **_):
    x, bad = laws[0], float(out.mean)
    under = float(x.cdf(np.nextafter(low, -np.inf) if isinstance(x, (Discrete, Samples)) else low))
    over = max(bad - under, 0.0)
    s, m = x.std, x.mean
    cp = (high - low) / (6 * s) if s else None
    cpk = min(high - m, m - low) / (3 * s) if s else None
    d = (low + high) / 2 - m
    centered = float(1 - x.cdf(high - d) + x.cdf(low - d))
    lo, hi = span(x)
    out = [{"stats": [["Rebut", pct(bad)], ["Cpk", cpk], ["Cp", cp]]},
           {"text": f"{_num(1e6 * bad)} pièces par million sont hors tolérance : {_share(under)} trop petites, {_share(over)} trop grandes."},
           chart([line(*curve(x, ends=(min(lo, low - .1 * (high - low)), max(hi, high + .1 * (high - low)))), "pièces")], "valeur", marks=[[low, "mini"], [high, "maxi"]])]
    if cpk is not None:
        out.append({"text": "Cpk : " + ("très bien, au-dessus de 1,67." if cpk >= 1.67 else "bien, au-dessus de 1,33, la valeur souvent demandée." if cpk >= 1.33 else "juste suffisant, entre 1 et 1,33." if cpk >= 1 else "insuffisant, sous 1.")
                    + " Cp : la valeur de Cpk si la production était parfaitement centrée."})
        if centered < .8 * bad:
            out.append({"text": f"Décaler la moyenne de {_num(d)} suffirait à passer à {_num(1e6 * centered)} par million."})
    return out


def strength(laws, out, **_):
    r, s = laws
    p = float(out.mean)
    if isinstance(out, Samples) and p * len(out.samples) < 20:
        return [{"text": "Échec trop rare pour cette simulation. Branche les mêmes entrées sur « Probabilité d'événement rare » : A = charge, B = résistance."}]
    margin, sd = r.mean - s.mean, math.hypot(r.std, s.std)
    ends = min(span(r)[0], span(s)[0]), max(span(r)[1], span(s)[1])
    return [{"stats": [["Échec", pct(p)], ["Indice β", float(-ndtri(p)) if 0 < p < 1 else None], ["Marge moyenne", margin]]},
            {"text": f"La résistance vaut en moyenne {_num(r.mean / s.mean) if s.mean else '—'} fois la charge. " + (f"Un échec sur {_num(1 / p)}." if p > 0 else "Aucun échec possible.")},
            chart([line(*curve(s, ends=ends), "charge"), line(*curve(r, ends=ends), "résistance")], "valeur"),
            {"text": f"β compte les écarts-types qui séparent de l'échec. Repères : 3,8 pour un bâtiment courant sur 50 ans, 4,7 sur un an. Calcul rapide (marge / écart-type, vrai si tout est gaussien et indépendant) : {_num(margin / sd) if sd else '—'}."}]


def system(laws, out, kind, k, mission, names=(), **_):
    n = len(laws)
    names = list(names) or [f"pièce {i + 1}" for i in range(n)]
    if any(float(l.cdf(np.array(-1e-9))) > 0 for l in laws):
        raise ValueError("Une durée de vie ne peut pas être négative.")
    alive = float(1 - out.cdf(np.array(mission)))
    top = max(float(out.quantile(np.array(.995))), mission * 1.1)
    t = np.linspace(0, top, 121)
    words = {"series": "Tout doit marcher : le système s'arrête à la première panne.", "parallel": "Une seule pièce suffit : le système s'arrête à la dernière panne.",
             "k": f"Il faut au moins {k} pièces sur {n}."}[kind]
    rows = sorted(([names[i], pct(1 - l.cdf(np.array(mission))), l.mean] for i, l in enumerate(laws)), key=lambda r: r[1]["p"] if r[1]["p"] is not None else 0)
    lines = [line(t, 1 - out.cdf(t), "système", bold=True)] + [line(t, 1 - l.cdf(t), names[i], thin=True) for i, l in enumerate(laws[:7])]
    return [{"stats": [[f"Marche encore à {_num(mission)}", pct(alive)], ["Durée moyenne", out.mean], ["10 % en panne à", float(out.quantile(np.array(.1)))]]},
            {"text": words}, chart(lines, "durée", unit="%", marks=[[mission, "mission"]], title="Part encore en marche"),
            {"table": {"head": ["", f"Marche à {_num(mission)}", "Durée moyenne"], "rows": rows}},
            {"text": "Pour des sous-systèmes, branche la sortie de ce bloc sur un autre bloc « Système »."}]


def losses(laws, out, **_):
    if getattr(out, "is_complex", False):
        return []
    rows = []
    for p in (.1, .05, .01, .005, .001):
        try:
            rows.append([pct(p), float(out.quantile(np.array(1 - p))), tail_mean(out, p)])
        except ValueError:
            rows.append([pct(p), FEW, None])
    wild = not np.isfinite(laws[1].mean)          # des montants sans moyenne : la somme n'en a pas non plus
    none = float(out.cdf(np.array(0.0)) - out.cdf(np.nextafter(0.0, -1)))
    return [{"stats": [["Perte moyenne", None if wild else out.mean], ["Pire cas sur 100", rows[2][1]], ["Aucune perte", pct(none)]]},
            {"title": "Le pire cas"}, {"table": {"head": ["Chance", "Perte dépassée", "Moyenne au-delà"], "rows": [[*r[:2], None if wild else r[2]] for r in rows if r[2] is not None]}},
            {"text": "Attention : les montants n'ont pas de moyenne, la perte non plus. Un seul événement peut dépasser tout le reste : lis les quantiles." if wild else f"En moyenne {_num(laws[0].mean)} événements de {_num(laws[1].mean)} chacun."}]
