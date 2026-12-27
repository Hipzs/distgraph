"""Essais de durée de vie : pièces encore en marche à la fin, et essais faits plus chaud ou plus fort."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import optimize, stats

from .engine import weibull
from .metrics import _num, chart, line, pct
from .processes import _measures

BOLTZMANN = 8.617333e-5         # eV par kelvin
SAMPLE = "110 : 720 ; 950 ; 1100 ; 1250 ; 1500+\n130 : 310 ; 420 ; 510 ; 560 ; 700\n150 : 130 ; 180 ; 220 ; 260 ; 300"


def survivors(x, late):
    """Courbe de Kaplan-Meier : (durées, part encore en marche)."""
    t = np.unique(x[~late])
    alive = np.array([(x >= v).sum() for v in t])
    dead = np.array([((x == v) & ~late).sum() for v in t])
    return t, np.cumprod(1 - dead / alive)


def censored_fits(x, late):
    """Lois ajustées quand certaines durées ne sont que des minimums : (type de bloc, réglages, loi, score), la meilleure d'abord."""
    dead, held = x[~late], x[late]
    if len(dead) < 3:
        raise ValueError("Il faut au moins 3 durées complètes, sans « + ».")
    out = [("exponential", {"mean": float(x.sum() / len(dead))}, stats.expon(0, x.sum() / len(dead)))]

    def best(make, start):
        def loss(p):
            law = make(p)
            with np.errstate(all="ignore"):
                v = -law.logpdf(dead).sum() - law.logsf(held).sum()
            return v if math.isfinite(v) else 1e300
        return optimize.minimize(loss, start, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 2000}).x
    m, s = math.log(x.mean()), max(float(np.log(dead).std()), .05)
    k, c = np.exp(best(lambda p: stats.weibull_min(math.exp(p[0]), 0, math.exp(p[1])), [math.log(1.2 / s), m]))
    out.append(("weibull", {"shape": float(k), "scale": float(c)}, stats.weibull_min(k, 0, c)))
    a, b = best(lambda p: stats.lognorm(math.exp(p[1]), 0, math.exp(p[0])), [m, math.log(s)])
    out.append(("lognormal", {"mu": float(a), "sigma": min(float(math.exp(b)), 5.0)}, stats.lognorm(math.exp(b), 0, math.exp(a))))
    g, h = np.exp(best(lambda p: stats.gamma(math.exp(p[0]), 0, math.exp(p[1])), [0, m]))
    out.append(("gamma", {"shape": float(g), "scale": float(h)}, stats.gamma(g, 0, h)))
    score = lambda f: 2 * len(f[1]) - 2 * float(f[2].logpdf(dead).sum() + f[2].logsf(held).sum())
    return sorted(((*f, score(f)) for f in out), key=lambda f: f[3])


@lru_cache(32)
def _fit(text, use, model):
    rows = []
    for row in text.splitlines():
        if row.strip():
            level, sep, times = row.partition(":")
            try:
                level = float(level.replace(",", "."))
            except ValueError:
                sep = ""
            if not sep:
                raise ValueError(f"« {row.strip()} » : écris le niveau d'essai, deux points, puis les durées. Par exemple 110 : 720 ; 950 ; 1500+")
            rows.append((level, _measures(times)))
    if len({r[0] for r in rows}) < 2:
        raise ValueError("Il faut au moins deux niveaux d'essai différents pour prolonger jusqu'aux conditions normales.")
    if model == "heat" and min(use, *(r[0] for r in rows)) <= -273.15 or model == "power" and min(use, *(r[0] for r in rows)) <= 0:
        raise ValueError("Température au-dessus de −273 °C, ou effort positif.")
    pull = (lambda s: 1 / (BOLTZMANN * (np.asarray(s, float) + 273.15))) if model == "heat" else (lambda s: -np.log(np.asarray(s, float)))
    s = np.array([r[0] for r in rows for _ in r[1]])
    t = np.array([v for r in rows for v, _ in r[1]])
    late = np.array([c for r in rows for _, c in r[1]])
    if (t <= 0).any() or (~late).sum() < 4:
        raise ValueError("Il faut des durées positives, dont au moins 4 pannes (sans « + »).")
    if len({float(v) for v in s[~late]}) < 2:
        raise ValueError("Il faut des pannes à au moins deux niveaux d'essai : avec un seul, on ne peut pas savoir combien forcer accélère les pannes.")
    if all(np.ptp(np.log(t[(s == v) & ~late])) < 1e-3 for v in set(s[~late])):
        raise ValueError("À chaque niveau, toutes les durées sont égales, ou presque : impossible de voir comment les pannes se dispersent. Vérifie les mesures.")
    x = pull(s)
    x0, xs = x.mean(), x.std()
    z, y = (x - x0) / xs, np.log(t)

    def loss(p):
        k = math.exp(min(p[2], 6))
        w = k * (y - p[0] - p[1] * z)
        return -np.where(late, 0, p[2] + w).sum() + np.exp(np.minimum(w, 500)).sum()
    slope, inter = np.polyfit(z, y, 1)
    a, b, lk = optimize.minimize(loss, [inter + .3, slope, .5], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000}).x
    scale = lambda v: np.exp(a + b * (pull(v) - x0) / xs)
    return {"k": math.exp(lk), "scale": scale, "gain": b / xs, "rows": rows, "levels": sorted({r[0] for r in rows})}


def accelerated_life(text, use=55, model="heat"):
    """Durée de vie au niveau normal `use`, d'après des essais plus durs. model : "heat" (Arrhenius, °C) ou "power" (puissance inverse)."""
    if model not in ("heat", "power"):
        raise ValueError('Essais : choisis "heat" ou "power".')
    f = _fit(str(text).strip(), float(use), model)
    if not f["gain"] > 0:
        raise ValueError("Dans ces essais, la durée de vie n'est pas plus courte quand on force : impossible de prolonger.")
    return weibull(f["k"], float(f["scale"](use)))


def life_report(laws, out, text, use, model, **_):
    f = _fit(str(text).strip(), float(use), model)
    low, high = min(use, f["levels"][0]), max(use, f["levels"][-1])
    x = np.linspace(low - .05 * (high - low), high + .05 * (high - low), 60)
    if model == "power":
        x = x[x > 0]
    middle = lambda v: f["scale"](v) * math.log(2) ** (1 / f["k"])
    pts = [(s, v) for s, ts in f["rows"] for v, late in ts if not late]
    name = "température d'essai (°C)" if model == "heat" else "effort"
    rows = [[_num(s), float(f["scale"](use) / f["scale"](s)), float(middle(s)), sum(len(ts) for v, ts in f["rows"] if v == s), sum(not c for v, ts in f["rows"] if v == s for _, c in ts)] for s in f["levels"]]
    return [{"stats": [["Durée médiane", float(middle(use))], ["10 % en panne à", float(out.quantile(np.array(.1)))], ["Énergie d'activation (eV)" if model == "heat" else "Exposant", float(f["gain"])]]},
            {"text": f"Une heure d'essai à {_num(f['levels'][-1])} use autant que {_num(rows[-1][1])} heures à {_num(use)}."},
            chart([line(x, middle(x), "durée médiane"), line(*zip(*pts), "pannes observées", points=True)], name, logy=True, marks=[[use, "usage"]]),
            {"table": {"head": ["Niveau", "Accélération", "Durée médiane", "Pièces", "Pannes"], "rows": rows}},
            {"text": f"Calcul exact, mais d'après {sum(len(ts) for _, ts in f['rows'])} pièces seulement : une autre série d'essais donnerait un autre résultat, surtout loin des niveaux essayés."},
            {"text": "On suppose que forcer accélère les pannes sans en changer la cause : même forme de loi à tous les niveaux. "
                     f"Forme trouvée : {_num(f['k'])}" + (" (usure)." if f["k"] > 1.1 else " (pannes au hasard)." if f["k"] > .9 else " (défauts de jeunesse).")}]
