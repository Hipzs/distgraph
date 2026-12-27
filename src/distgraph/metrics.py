"""Un nombre tiré d'une ou plusieurs lois, avec de quoi l'expliquer : pire cas, meilleur stock, période de retour…

Chaque fonction de KINDS reçoit les lois des entrées, exactes ou simulées, et rend (valeur, rapport).
Un rapport est une liste de morceaux que l'interface sait afficher, sans rien connaître du calcul :
{"title"}, {"text"}, {"stats": [[nom, valeur]]}, {"table": {"head", "rows"}}, {"chart": {…}} (voir `chart`).
Une valeur est un nombre, un texte, ou `pct(p)` pour une probabilité.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.special import expit

from .laws import Continuous, Discrete, Samples

FEW = "Trop peu de tirages dans la zone demandée : choisis une probabilité moins extrême."


def clean(x):
    return float(x) if x is not None and np.isfinite(x) else None


def pct(p):
    return {"p": clean(p)}


def line(x, y, name="", **more):
    return {"name": name, "x": [clean(v) for v in x], "y": [clean(v) for v in y], **more}


def chart(lines, xlab="", title="", **more):
    """`more` : unit="%" ; logx, logy ; bands=[{"x", "lo", "hi"}] ; marks=[[x, texte]] ; levels=[[y, texte]] ; ylab."""
    return {"chart": {"lines": lines, "xlab": xlab, "title": title, **more}}


@lru_cache(64)
def _without_law(kind, options):
    return KINDS[kind](**dict(options))


def compute(kind, laws, options):
    value, report = KINDS[kind](*laws, **options) if laws else _without_law(kind, tuple(options.items()))
    if not np.isfinite(value):
        raise ValueError("Ce nombre est infini ou n'existe pas pour cette loi.")
    return {"kind": kind, "value": float(value), "report": report}


def span(law, p=.001):
    lo, hi = (float(v) for v in law.quantile(np.array([p, 1 - p])))
    return (lo, hi) if hi > lo else (lo - 1, hi + 1)


def curve(law, n=160, p=.001, ends=None):
    """La densité (ou les bâtons ramenés à une densité) d'une loi, sur la partie visible."""
    lo, hi = ends or span(law, p)
    if isinstance(law, Discrete) and len(law.values) < 400:
        keep = (law.values >= lo) & (law.values <= hi)
        return law.values[keep], law.probs[keep]
    n = n if not isinstance(law, Samples) else 60
    e = np.linspace(lo, hi, n + 1)
    y = np.diff(law.cdf(e)) / (e[1] - e[0])
    flat = np.ptp(y) < 1e-9 * np.max(y, initial=0)          # des écarts d'arrondi ne font pas une courbe
    return (e[1:] + e[:-1]) / 2, np.full(n, np.median(y)) if flat else y


def excess(law, q, above=True):
    """E[(X − q)⁺], ou E[(q − X)⁺] : ce qui dépasse en moyenne, zéro compté quand rien ne dépasse."""
    q = np.atleast_1d(np.asarray(q, float))
    sign = 1 if above else -1
    if isinstance(law, (Discrete, Samples)):
        v = law.values if isinstance(law, Discrete) else law.samples
        p = law.probs if isinstance(law, Discrete) else np.full(len(v), 1 / len(v))
        total, first = np.append(np.cumsum((v * p)[::-1])[::-1], 0), np.append(np.cumsum(p[::-1])[::-1], 0)
        i = np.searchsorted(v, q, side="right")
        over = total[i] - q * first[i]
        return over if above else over - (law.mean - q)
    if not np.isfinite(law.mean):
        raise ValueError("La moyenne de cette loi est infinie : cette question n'a pas de réponse.")
    x = np.unique(np.concatenate([law.quantile(expit(np.linspace(-30, 30, 1201))), q]))
    F = law.cdf(x)
    side = 1 - F if above else F
    parts = np.diff(x) * (side[1:] + side[:-1]) / 2
    whole = np.append(np.cumsum(parts[::-1])[::-1], 0) if above else np.insert(np.cumsum(parts), 0, 0)
    out = whole[np.searchsorted(x, q)]
    return np.maximum(out, 0) * abs(sign)


def tail_mean(law, p, side="above"):
    """Moyenne des p pires cas."""
    if isinstance(law, (Discrete, Samples)):
        v = law.values if isinstance(law, Discrete) else law.samples
        w = law.probs if isinstance(law, Discrete) else np.full(len(v), 1 / len(v))
        if isinstance(law, Samples) and len(v) * p < 20:
            raise ValueError(FEW)
        if side == "above":
            v, w = v[::-1], w[::-1]
        c = np.cumsum(w)
        part = np.maximum(np.minimum(c, p) - (c - w), 0)
        return float(v @ part / part.sum())
    if not np.isfinite(law.mean):
        raise ValueError("La moyenne de cette loi est infinie : la perte moyenne au-delà d'une limite aussi.")
    # Moyenne des quantiles au-delà, en échelle logarithmique : précise même pour une queue lourde.
    t, w = np.polynomial.legendre.leggauss(12)
    e = np.linspace(0, 27 + math.log(p), 41) if p > 1e-10 else np.linspace(0, 8, 21)
    half = np.diff(e)[:, None] / 2
    s = (e[:-1, None] + half + half * t).ravel()
    w = (half * w).ravel() * np.exp(-s)
    level = p * np.exp(-s)
    return float(law.quantile(1 - level if side == "above" else level) @ w / w.sum())


def shortfall(law, p=.05, side="above"):
    q = float(law.quantile(np.array(1 - p if side == "above" else p)))
    es = tail_mean(law, p, side)
    lo, hi = span(law, min(p / 20, .001))
    x, y = curve(law, ends=(min(lo, es), max(hi, es)))
    levels = [v for v in (.1, .05, .025, .01, .005, .001) if not isinstance(law, Samples) or len(law.samples) * v >= 20]
    rows = [[pct(v), float(law.quantile(np.array(1 - v if side == "above" else v))), tail_mean(law, v, side)] for v in levels]
    return es, [
        {"stats": [["Moyenne au-delà", es], ["Limite", q], ["Part des cas", pct(p)]]},
        {"text": f"Dans les {_share(p)} pires cas, la valeur {'dépasse' if side == 'above' else 'passe sous'} la limite. "
                 "La moyenne au-delà dit de combien, et pas seulement si elle est franchie."},
        chart([line(x, y, "loi")], "valeur", marks=[[q, "limite"], [es, "moyenne au-delà"]]),
        {"title": "Selon la part de pires cas"}, {"table": {"head": ["Pires cas", "Limite", "Moyenne au-delà"], "rows": rows}}]


def _share(p):
    return f"{100 * p:.4g} %".replace(".", ",")


def best_order(law, under=5.0, over=1.0):
    """Quantité à prévoir quand il en manque (coût `under`) ou qu'il en reste (coût `over`)."""
    p = under / (under + over)
    if not 0 < p < 1 - 1e-13:
        raise ValueError("Un des coûts est immensément plus grand que l'autre : le mieux est de ne jamais prendre ce risque. Rapproche les deux coûts.")
    q = float(law.quantile(np.array(p)))
    lo, hi = span(law, .002)
    x = np.linspace(min(lo, q), max(hi, q), 121)
    if isinstance(law, Discrete):
        x = law.values[(law.values >= lo) & (law.values <= max(hi, q))] if len(law.values) < 400 else np.unique(np.round(x))
    cost = lambda v: under * excess(law, v) + over * excess(law, v, above=False)
    best, naive = float(cost(q)[0]), float(cost(law.mean)[0])
    return q, [
        {"stats": [["À prévoir", q], ["Coût moyen", best], ["Risque de manquer", pct(1 - law.cdf(q))]]},
        {"text": f"Le bon niveau couvre au moins {_share(p)} des cas : c'est {_num(under)} / ({_num(under)} + {_num(over)}). Prévoir la moyenne coûterait {_num(naive)} au lieu de {_num(best)}."},
        *([{"text": "Attention : une quantité négative n'a pas de sens : ta loi de demande descend sous 0. Prends une loi toujours positive, comme la loi gamma."}] if q < 0 else []),
        {"title": "Coût moyen selon la quantité prévue"}, chart([line(x, cost(x), "coût")], "quantité prévue", marks=[[q, "le mieux"]])]


def _num(x):
    """Un nombre écrit à la française : 0,0123 ; 12 345 ; 3,49e-7."""
    if not math.isfinite(x) or x and not 1e-4 <= abs(x) < 1e12:
        return f"{x:.3g}".replace(".", ",").replace("e-0", "e-").replace("e+", "e")
    whole = len(str(int(abs(x))))
    return f"{round(x):,}".replace(",", "\u202f") if whole >= 4 else f"{x:.4g}".replace(".", ",")


def best_cut(h0, h1, prior=.1, alarm=1.0, miss=10.0):
    """Seuil au moindre coût moyen : fausse alerte (sous H0) contre cas manqué (sous H1)."""
    grid = expit(np.linspace(-16, 16, 1501))
    x = np.unique(np.concatenate([h0.quantile(grid), h1.quantile(grid)]))
    above = lambda s: (1 - prior) * alarm * (1 - h0.cdf(s)) + prior * miss * h1.cdf(s)
    below = lambda s: (1 - prior) * alarm * h0.cdf(s) + prior * miss * (1 - h1.cdf(s))
    up = float(above(x).min()) <= float(below(x).min()) * (1 + 1e-9)          # de quel côté du seuil sont les cas à trouver ?
    cost = above if up else below
    c = cost(x)
    f0, f1 = (np.diff(l.cdf(x), prepend=0, append=1) for l in (h0, h1))
    zones = float(np.minimum((1 - prior) * alarm * f0, prior * miss * f1).sum())          # le mieux possible, avec autant de limites qu'il faut
    i = int(np.argmin(c))
    if all(isinstance(l, Continuous) for l in (h0, h1)) and 0 < i < len(x) - 1:
        for _ in range(4):
            x2 = np.linspace(x[max(i - 1, 0)], x[min(i + 1, len(x) - 1)], 41)
            c2 = cost(x2)
            x, c, i = x2, c2, int(np.argmin(c2))
    s, low = float(x[i]), float(c[i])
    ends = min(span(h0)[0], span(h1)[0]), max(span(h0)[1], span(h1)[1])
    t = np.linspace(*ends, 161)
    never, always = prior * miss, (1 - prior) * alarm
    out = [{"stats": [["Seuil", s], ["Coût moyen", low], ["Cas manqués", pct(h1.cdf(s) if up else 1 - h1.cdf(s))]]},
           {"text": f"{'Au-dessus' if up else 'En dessous'} du seuil, on agit. Fausses alertes : {_share(float(1 - h0.cdf(s) if up else h0.cdf(s)))} des cas normaux."}]
    if low > .999 * min(never, always):
        out.append({"text": "Avec ces coûts, le test n'apporte rien : le moins cher est de " + ("ne jamais agir." if never <= always else "toujours agir.")})
    else:
        out.append({"text": f"Sans test, le mieux serait de {'ne jamais agir' if never <= always else 'toujours agir'}, pour un coût moyen de {_num(min(never, always))}."})
    if zones < .97 * low and x[0] < s < x[-1] or zones < .9 * low:
        out.append({"text": f"Attention : un seul seuil ne suffit pas ici : en agissant des deux côtés, ou entre deux valeurs, le coût moyen descendrait à {_num(zones)}."})
    return s, out + [{"title": "Coût moyen selon le seuil"}, chart([line(t, cost(t), "coût")], "seuil", marks=[[s, "le mieux"]])]


def return_level(law, years=100.0, life=50.0):
    """Valeur dépassée en moyenne une fois toutes les `years` périodes, X étant le maximum d'une période."""
    if isinstance(law, Samples) and len(law.samples) / years < 20:
        raise ValueError(FEW)
    level = float(law.quantile(np.array(1 - 1 / years)))
    T = np.geomspace(1.05, max(1000, 3 * years) if not isinstance(law, Samples) else len(law.samples) / 20, 90)
    p = float(law.sf(np.array(level))) if isinstance(law, Discrete) else 1 / years          # une loi discrète saute par-dessus la chance voulue
    ever = lambda n: -math.expm1(n * math.log1p(-p)) if p < 1 else 1.0
    return level, [
        {"stats": [["Valeur de retour", level], ["Chaque période", pct(p)], [f"En {_num(life)} périodes", pct(ever(life))]]},
        {"text": f"« Une fois tous les {_num(years)} ans » ne veut pas dire « pas avant {_num(years)} ans » : sur {_num(years)} périodes, elle est dépassée au moins une fois dans {_share(ever(years))} des cas."},
        *([{"text": f"Attention : cette loi est discrète. Aucune valeur n'est dépassée exactement une fois sur {_num(years)} : celle-ci l'est {_share(p)} du temps." if p > 0 else "Attention : cette valeur est la plus grande possible, elle n'est jamais dépassée."}] if isinstance(law, Discrete) and abs(p * years - 1) > 1e-6 else []),
        {"title": "Valeur selon la période de retour"}, chart([line(T, law.quantile(1 - 1 / T), "valeur")], "période de retour", logx=True, marks=[[years, f"{_num(years)}"]])]


KINDS = {"shortfall": shortfall, "order": best_order, "cut": best_cut, "return": return_level}


# --- fiabilité, essais, prévisions ------------------------------------------------------
def availability(up, down, units=1, need=1, period=8760.0):
    """Part du temps où au moins `need` machines sur `units` marchent, chacune tombant en panne puis étant réparée."""
    if min(up.quantile(np.array(1e-6)), down.quantile(np.array(1e-6))) < -1e-9:
        raise ValueError("Une durée de marche ou de réparation ne peut pas être négative.")
    if not (np.isfinite(up.mean) and np.isfinite(down.mean)) or up.mean + down.mean <= 0:
        raise ValueError("Il faut des durées moyennes finies.")
    one = up.mean / (up.mean + down.mean)
    at = lambda n, k: sum(math.comb(n, j) * one ** j * (1 - one) ** (n - j) for j in range(k, n + 1))
    out = at(units, need)
    rows = [[f"{n}", pct(at(n, need)), period * (1 - at(n, need))] for n in range(need, max(units, need) + 4)]
    return out, [
        {"stats": [["Disponibilité", pct(out)], ["Arrêt par période", period * (1 - out)], ["Pannes par machine", period / (up.mean + down.mean)]]},
        {"text": f"Une seule machine marche {_share(one)} du temps : {_num(up.mean)} de marche pour {_num(down.mean)} de réparation, en moyenne. "
                 "Seules les moyennes comptent à la longue, pas la forme des lois."},
        {"title": f"Avec d'autres nombres de machines, {need} nécessaire{'s' if need > 1 else ''}"},
        {"table": {"head": ["Machines", "Disponibilité", f"Arrêt sur {_num(period)}"], "rows": rows}},
        {"text": "On suppose les machines indépendantes, chacune avec son réparateur."}]


def _coverage(law, n, level):
    """Part des échantillons dont l'intervalle de Student contient vraiment la moyenne (simulation)."""
    from scipy import stats
    if n > 1000:
        return level
    rng, times = np.random.default_rng(0), 4000
    pool = np.asarray(law.quantile((np.arange(100_000) + rng.random(100_000)) / 100_000), float)
    x = pool[rng.integers(0, len(pool), (times, n))]
    half = stats.t.ppf(.5 + level / 2, n - 1) * x.std(1, ddof=1) / np.sqrt(n)
    return float((np.abs(x.mean(1) - law.mean) <= half).mean())


def precision(law, n=30, what="mean", level=.95, goal=.1):
    """Demi-largeur de l'intervalle de confiance qu'on aura après n mesures."""
    from scipy import stats
    if not law.std > 0 or not np.isfinite(law.std):
        raise ValueError("Cette loi n'a pas d'écart-type fini et non nul : la précision ne peut pas être prévue.")
    q = .5 + level / 2
    if what == "mean":
        half = lambda m: stats.t.ppf(q, m - 1) * law.std / np.sqrt(m)
    elif what == "std":
        g = np.linspace(-12, 12, 4001)
        u = expit(g)
        w = u * expit(-g)
        z = (law.quantile(u) - law.mean) / law.std
        k = float(w @ z ** 4 / (w @ z ** 2) ** 2 * w.sum())
        half = lambda m: stats.norm.ppf(q) * law.std / 2 * np.sqrt(max(k - 1, 1e-9) / m)
    else:
        def half(m):
            d = np.minimum(stats.norm.ppf(q) / (2 * np.sqrt(m)), .4999)
            return (law.quantile(.5 + d) - law.quantile(.5 - d)) / 2
    half1 = lambda m: float(half(np.asarray(float(m))))
    lo, hi = 2, 4
    while half1(hi) > goal and hi < 1e12:
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if half1(mid) <= goal else (mid, hi)
    need = 2 if half1(2) <= goal else hi if hi < 1e12 else None
    real = _coverage(law, n, level) if what == "mean" and not getattr(law, "normal", None) else level
    m = np.unique(np.round(np.geomspace(2, max(4 * n, 2 * (need or n), 20), 70)))
    name = {"mean": "la moyenne", "std": "l'écart-type", "median": "la médiane"}[what]
    out = half1(n)
    return out, [
        {"stats": [["Précision ±", out], ["Mesures", n], [f"Pour ± {_num(goal)}", need]]},
        {"text": f"Après {_num(n)} mesures, on connaîtra {name} à ± {_num(out)} près, avec une confiance de {_share(level)}."
                 + (f" Pour ± {_num(goal)}, il en faut {_num(need)}." if need else f" ± {_num(goal)} est hors d'atteinte.")},
        chart([line(m, half(m), "précision")], "nombre de mesures", logx=True, marks=[[n, f"{n}"]], levels=[[goal, "voulu"]]),
        *([{"text": f"Attention : ta loi est trop étalée d'un côté pour {_num(n)} mesures. L'intervalle ne contiendra la vraie moyenne que {_share(real)} du temps, et non {_share(level)}."}] if real < level - .02 else []),
        *([{"text": f"L'écart-type est estimé avec les mêmes {_num(n)} mesures (loi de Student). S'il est déjà connu, ce serait ± {_num(stats.norm.ppf(q) * law.std / np.sqrt(n))}."}] if what == "mean" else []),
        {"text": "Pour être deux fois plus précis, il faut quatre fois plus de mesures."}]


def check(law, data=()):
    """Les résultats observés ressemblent-ils à ce qui était prévu ? Valeur : part des résultats dans l'intervalle à 80 %."""
    from scipy import stats
    x = np.array(data, float)
    if len(x) < 3:
        raise ValueError("Écris au moins 3 résultats observés, séparés par des points-virgules.")
    before = law.cdf(np.nextafter(x, -np.inf)) if isinstance(law, (Discrete, Samples)) else law.cdf(x)
    u = (before + law.cdf(x)) / 2
    inside = lambda p: float(((u >= (1 - p) / 2) & (u <= (1 + p) / 2)).mean())
    n, center, wide = len(x), (u.mean() - .5) * math.sqrt(12 * len(x)), (u.var() * 12 - 1) / math.sqrt(.8 / len(x)) if len(x) > 1 else 0
    say = []
    if abs(center) > 2:
        say.append(f"Les résultats sont trop souvent {'plus hauts' if center > 0 else 'plus bas'} que prévu.")
    elif wide > 2:
        say.append("Prévisions trop sûres d'elles : les résultats tombent trop souvent loin du centre. L'incertitude était sous-estimée.")
    elif wide < -1.9:
        say.append("Prévisions trop prudentes : les résultats restent plus près du centre que prévu.")
    else:
        say.append("Rien ne contredit les prévisions." + (" Mais avec si peu de résultats, seule une grosse erreur se verrait." if n < 20 else ""))
    s, p = np.sort(u), float(stats.kstest(u, "uniform").pvalue)
    return inside(.8), [
        {"stats": [["Dans l'intervalle à 80 %", pct(inside(.8))], ["Résultats", n], ["Accord (test)", pct(p)]]}, {"text": say[0]},
        {"title": "Part des résultats dans chaque intervalle prévu"},
        {"table": {"head": ["Intervalle prévu", "Résultats dedans"], "rows": [[pct(q), pct(inside(q))] for q in (.5, .8, .95)]}},
        {"title": "Prévu contre observé"},
        chart([line([0, *s, 1], [0, *((np.arange(n) + .5) / n), 1], "observé"), line([0, 1], [0, 1], "idéal", dash=True)], "probabilité annoncée", unit="%"),
        {"text": "Sur la diagonale : ce qui était annoncé 3 fois sur 10 arrive 3 fois sur 10. « Accord » : chance d'un écart au moins aussi grand si les prévisions étaient justes ; sous 5 %, méfiance."}]


def _looks(K, bound, drift):
    """Chance de franchir ±bound[k] pour la première fois au regard k, la statistique avançant de `drift` au total."""
    t = np.arange(1, K + 1) / K
    from scipy.special import ndtr
    out, x, f = [], None, None
    for k in range(K):
        edge, step = bound[k] * math.sqrt(t[k]), math.sqrt(1 / K)
        if x is None:
            out.append(float(ndtr((-edge - drift / K) / step) + 1 - ndtr((edge - drift / K) / step)))
        else:
            m = x + drift / K
            out.append(float((ndtr((-edge - m) / step) + ndtr((m - edge) / step)) @ f))
        g, w = np.polynomial.legendre.leggauss(120)
        y = edge * g
        d = np.exp(-((y - drift / K) / step) ** 2 / 2)[None] if x is None else np.exp(-((y[:, None] - m) / step) ** 2 / 2).T
        f = (d[0] if x is None else f @ d) * w * edge / step / math.sqrt(2 * math.pi)
        x = y
    return np.array(out)


def interim(looks=5, alpha=.05, rule="obf", power=.9):
    """Regarder un essai `looks` fois en cours de route : risque réel de fausse alerte avec cette règle d'arrêt."""
    from scipy.optimize import brentq
    from scipy.special import ndtri
    z, t = float(-ndtri(alpha / 2)), np.arange(1, looks + 1) / looks
    shape = {"none": np.ones(looks), "pocock": np.ones(looks), "obf": 1 / np.sqrt(t)}[rule]
    risk = lambda c: _looks(looks, c * shape, 0).sum()
    c = z if rule == "none" or looks == 1 else brentq(lambda c: risk(c) - alpha, z * .8, 3 * z + 2)
    bound, drift = c * shape, z - float(ndtri(1 - power))
    under, naive = _looks(looks, bound, 0), float(_looks(looks, np.full(looks, z), 0).sum())
    grow = 1.0
    if rule != "none" and looks > 1:
        grow = brentq(lambda g: _looks(looks, bound, drift * math.sqrt(g)).sum() - power, .5, 3) if power > alpha else 1.0
    real = _looks(looks, bound, drift * math.sqrt(grow))
    size = grow * (1 - ((1 - t) * real).sum())
    from scipy.special import ndtr
    rows = [[f"{k + 1}", f"{100 * t[k]:.0f} %", float(bound[k]), pct(2 * ndtr(-bound[k])), pct(real[:k + 1].sum())] for k in range(looks)]
    return float(under.sum()), [
        {"stats": [["Fausse alerte réelle", pct(under.sum())], ["Sans correction", pct(naive)], ["Mesures en moyenne", pct(size)]]},
        {"text": (f"Regarder {looks} fois et s'arrêter dès que p < {_share(alpha)} se trompe {_share(naive)} du temps, pas {_share(alpha)}." if looks > 1 else f"Un seul regard, à la fin : c'est un test ordinaire, qui se trompe {_share(alpha)} du temps.")
                 + ("" if rule == "none" else f" Avec ces seuils, le risque reste à {_share(alpha)}. Il faut prévoir {_share(grow)} des mesures d'un essai sans regard, mais on s'arrête souvent avant.")},
        {"title": "À chaque regard, s'arrêter si"},
        {"table": {"head": ["Regard", "Mesures", "|Z| dépasse", "ou p sous", "Déjà arrêté, si l'effet existe"], "rows": rows}},
        {"text": f"« Mesures en moyenne » : par rapport à un essai sans regard, quand l'effet cherché existe. Un essai sans regard le verrait {_share(power)} du temps."}]


KINDS |= {"availability": availability, "precision": precision, "check": check, "interim": interim}
TOGETHER = {}               # mesures qui ont besoin des tirages conjoints des entrées : voir rare.py et place.py
