"""Mesures qui portent sur les tirages conjoints : événement très rare, et zone autour d'une position.

Un événement à une chance sur un milliard ne se voit jamais dans une simulation simple. On écrit tous les tirages du
projet à partir de gaussiennes, on s'approche de l'événement par paliers (« subset simulation »), puis on tire autour
des cas trouvés en corrigeant chaque tirage de son poids (« importance sampling »).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

from . import metrics
from .engine import MAX_DRAWS, NUMBERS, RV, NotExact, Sampler, _draw_cost, as_rv
from .laws import Circle, ComplexNormal, Discrete, IidVector, VectorNormal
from .metrics import _num, chart, line, pct

MAX_SOURCES = 400
STAGE = 3000


class _Driven(Sampler):
    """Un tirage entièrement déterminé par des gaussiennes : z a une ligne par tirage, une colonne par hasard élémentaire."""

    def __init__(self, z, feed=None):
        super().__init__(len(z) if feed is None else feed.rows, 0)
        self.feed = feed or _Feed(z)

    def _draw(self, node):
        if node.op == "source":
            return _from_normal(node.params["law"], self.feed, self.n)
        if node.op in ("given", "compound", "made"):
            raise ValueError("Un bloc placé avant fait ses tirages à sa façon (« Loi conditionnelle X | C », pertes cumulées, file…) : cette méthode ne peut pas le piloter.")
        if node.op in NUMBERS:
            return np.full(self.n, Sampler(20_000, 0).sample(node)[0])
        return super()._draw(node)

    def _repeat(self, node):
        from .engine import _aggregate
        n, agg, k = (node.params[p] for p in ("n", "agg", "k"))
        size = (node.dim,) if node.dim else ()
        inner = _Driven(None, self.feed.split(n))
        x = np.broadcast_to(inner.sample(node.inputs[0]), (self.n * n, *size)).reshape(self.n, n, *size)
        return _aggregate(x, agg, k)


class _Feed:
    """Distribue les colonnes de z, dans un ordre toujours le même."""

    def __init__(self, z, copies=1, at=None):
        self.z, self.copies, self.at = z, copies, at or [0]
        self.rows = len(z) * copies

    def split(self, n):
        return _Feed(self.z, self.copies * n, self.at)

    def take(self, k):
        need = k * self.copies
        i, self.at[0] = self.at[0], self.at[0] + need
        if self.at[0] > MAX_SOURCES:
            raise ValueError(f"Trop de tirages élémentaires pour cette méthode : au plus {MAX_SOURCES}.")
        if self.at[0] > self.z.shape[1]:             # premier passage : on compte seulement
            return np.zeros((self.rows, k))
        return self.z[:, i:self.at[0]].reshape(self.rows, k)


def _from_normal(law, feed, n):
    if isinstance(law, Discrete) and law.is_point:
        return np.full(n, law.values[0])
    if isinstance(law, IidVector):
        return _scalar(law.component, feed.take(law.dim))
    if isinstance(law, VectorNormal):
        w, v = np.linalg.eigh(law.cov)
        half = v * np.sqrt(np.maximum(w, 0))
        if not law.is_complex:
            return law.mean + feed.take(law.dim) @ half.T
        z = feed.take(2 * law.dim)
        return law.mean + (z[:, :law.dim] + 1j * z[:, law.dim:]) / math.sqrt(2) @ half.T
    if isinstance(law, ComplexNormal):
        z = feed.take(2)
        return law.mean + (z[:, 0] + 1j * z[:, 1]) * math.sqrt(law.var / 2)
    if isinstance(law, Circle):
        u = ndtr(feed.take(1)[:, 0])
        return law.radius * np.exp(2j * np.pi * (np.floor(u * law.phases) / law.phases if law.phases else u))
    return _scalar(law, feed.take(1))[:, 0]


def _scalar(law, z):
    if getattr(law, "normal", None):
        return law.normal[0] + law.normal[1] * z
    if getattr(law, "gamma", None) and law.gamma[0] == 1:
        return -law.gamma[1] * log_ndtr(-z)          # précis loin dans les deux queues
    if getattr(law, "family", None) and law.family[0] == "lognormal":
        return np.exp(law.family[1][0] + law.family[1][1] * z)
    if getattr(law, "family", None) and law.family[0] == "weibull":
        return law.family[1][1] * (-log_ndtr(-z)) ** (1 / law.family[1][0])
    if isinstance(law, Discrete):
        return law.quantile(ndtr(z))
    # Les quantiles coûtent cher : une table suffit, elle est serrée jusqu'aux queues.
    g = np.linspace(-8.2, 8.2, 2001)
    table = law.__dict__.get("_rare_table")
    if table is None:
        table = law._rare_table = law.quantile(np.clip(ndtr(g), 1e-300, 1 - 1e-16))
    return np.interp(z, g, table)


def _climb(value, d, rng):
    """Paliers successifs jusqu'à value(z) > 0 : (probabilité, cas trouvés, valeurs et niveaux pour le dessin)."""
    z = rng.standard_normal((STAGE, d))
    y, p, keep, seen = value(z), 1.0, STAGE // 10, []
    for _ in range(40):
        hit = y > 0
        level = np.partition(y, -keep)[-keep]
        if hit.sum() >= keep or level > 0:
            return p * hit.mean(), z[hit], seen + [(np.sort(y), p)]
        ahead = y > level if (y > level).sum() >= keep // 4 else y >= level
        if ahead.mean() > .9:                   # palier plat : l'événement ne se laisse pas approcher
            return p * hit.mean(), z[hit], seen
        seen.append((np.sort(y), p))
        p *= ahead.mean()
        at, fy = z[ahead], y[ahead]
        reach, chain, chain_y = .6, [], []
        steps = max(1, -(-STAGE // len(at)))
        for _ in range(3 * steps):              # marche au hasard qui garde la loi gaussienne, au-dessus du palier
            new = math.sqrt(1 - reach ** 2) * at + reach * rng.standard_normal(at.shape)
            fn = value(new)
            ok = fn > level if level < y.max() else fn >= level
            at, fy = np.where(ok[:, None], new, at), np.where(ok, fn, fy)
            reach = min(max(reach * math.exp((ok.mean() - .4) * .5), .02), .98)
            chain.append(at)
            chain_y.append(fy)
        z, y = (np.concatenate(c[-steps:])[:STAGE] for c in (chain, chain_y))
    return p * (y > 0).mean(), z[y > 0], seen


def _around(value, found, d, rng, n=60_000):
    """Estimation sans biais : on tire autour des cas trouvés, chaque tirage compte pour son poids."""
    if len(found) < 10 or d > 60:
        return None
    c = found[rng.choice(len(found), min(60, len(found)), replace=False)]
    c = c * .5 + .5 * c.mean(0) if d > 10 else c
    s = .9
    z = c[rng.integers(len(c), size=n)] + s * rng.standard_normal((n, d))
    far = (z ** 2).sum(1)[:, None] - 2 * z @ c.T + (c ** 2).sum(1)
    log_q = logsumexp(-far / (2 * s * s), axis=1) - math.log(len(c)) - d * math.log(s)
    w = np.exp(-(z ** 2).sum(1) / 2 - log_q) * (value(z) > 0)
    p = float(w.mean())
    return (p, float(w.std() / math.sqrt(n) / p)) if p > 0 else None


def _ends(law):
    return (law.values[0], law.values[-1]) if isinstance(law, Discrete) and law.whole is None else (law.lo, law.hi)


class Rare:
    """P(X > s), aussi petite soit-elle."""

    @staticmethod
    def exact(solver, inputs, options):
        a, b = inputs
        if a is b:
            return Rare.tell(0.0, None, [], options, True)
        try:          # même la plus grande valeur de A reste sous la plus petite de B
            (_, top), (low, _) = (_ends(solver.law(i)) for i in inputs)
            if top <= low:
                return Rare.tell(0.0, None, [], options, True)
        except (NotExact, ValueError):
            pass
        try:
            p = solver.law(a > b).mean
        except NotExact:
            return None
        if p < 1e-13:                           # la soustraction 1 − F n'a plus assez de chiffres
            try:
                d = solver.law(b - a)
            except NotExact:
                return None
            p = float(d.cdf(np.array(-5e-324 if isinstance(d, Discrete) else 0.0)))
            if p == 0 and getattr(d, "normal", None) and d.std > 0:
                p = 1e-300          # possible, mais trop petit pour un nombre à virgule
            if p < 1e-13 and not getattr(d, "normal", None):
                return None
        return Rare.tell(p, None, [], options, True)

    @staticmethod
    def draw(inputs, n, rng, options):
        a, b = inputs
        event = a - b
        rng = np.random.default_rng(1)
        count = _Driven(np.zeros((2, 0)))
        count.sample(event)
        d = count.feed.at[0]
        if not d:
            raise ValueError("Rien n'est aléatoire ici.")
        if STAGE * 300 * _draw_cost(event) > MAX_DRAWS * 5:
            raise ValueError("Projet trop lourd pour cette méthode.")

        def value(z):
            return np.broadcast_to(np.real(_Driven(z).sample(event)), len(z)).astype(float)
        plain = np.concatenate([value(rng.standard_normal((20_000, d))) > 0 for _ in range(3)])
        if plain.mean() > .02:          # pas si rare : compter suffit
            p = float(plain.mean())
            return Rare.tell(p, math.sqrt((1 - p) / p / len(plain)), [], options, False, "en comptant les cas")
        runs = [_climb(value, d, rng) for _ in range(3)]
        ps = np.array([r[0] for r in runs])
        found = np.concatenate([r[1] for r in runs])
        best = _around(value, found, d, rng)
        if best and best[1] < .15:
            p, err, how = *best, "autour des cas trouvés"
        elif ps.mean() > 0:
            p, err, how = float(ps.mean()), float(ps.std(ddof=1) / math.sqrt(3) / ps.mean()), "par paliers"
        else:
            raise ValueError("Aucun cas trouvé, même en s'approchant par paliers : l'événement est impossible, ou il arrive par un saut que cette méthode ne voit pas venir.")
        return Rare.tell(p, max(err, .01), runs[0][2], options, False, how)

    @staticmethod
    def tell(p, err, seen, options, exact, how=""):
        if p <= 0:
            return {"kind": "rare", "value": 0.0, "stderr": 0.0, "report": [{"stats": [["Probabilité", pct(0)], ["Précision", "exacte"]]}, {"text": "Impossible : X ne dépasse jamais cette valeur."}]}
        once = "impossible à écrire" if p <= 0 else _num(float(f"{1 / p:.3g}"))
        out = [{"stats": [["Probabilité", pct(p)], ["Une fois sur", 1 / p if p > 0 else None], ["Précision", "exacte" if exact else f"± {200 * err:.0f} %"]]},
               {"text": f"Environ une fois sur {once}." + ("" if exact else f" Une simulation simple aurait besoin d'environ {_num(float(f"{100 / p:.3g}"))} tirages pour la voir ; ici, elle est estimée {how}.")}]
        if seen:
            x = np.concatenate([y[:-len(y) // 10] if i < len(seen) - 1 else y for i, (y, _) in enumerate(seen)])
            t = np.concatenate([(q * (1 - np.arange(len(y)) / len(y)))[:-len(y) // 10 if i < len(seen) - 1 else None] for i, (y, q) in enumerate(seen)])
            pick = np.linspace(0, len(x) - 1, 150).astype(int)
            out += [{"title": "Les paliers"}, chart([line(x[pick], t[pick], "P(X − s > x)")], "X − s", logy=True, marks=[[0, "événement"]])]
        return {"kind": "rare", "value": float(p), "report": out, "stderr": 0.0 if exact else p * err}


def rare_event(a, b=0):
    """Probabilité que a dépasse b, même s'il n'y a qu'une chance sur un milliard."""
    return RV("metric", (a, b), kind="rare", options={})


# --- zone autour d'une position ----------------------------------------------------------
class Zone:
    @staticmethod
    def exact(solver, inputs, options):
        x, y = inputs
        try:
            a, b = solver.law(x), solver.law(y)
        except NotExact:
            return None
        if not (getattr(a, "normal", None) and getattr(b, "normal", None)):
            return None
        from .engine import _reaches
        if _reaches(x, ())[0] & _reaches(y, ())[0]:
            pair = solver._pair(x, y, "abs")
            if pair is None:
                return None
            vx, vy, link = pair
        else:
            vx, vy, link = a.std ** 2, b.std ** 2, 0.0
        s = Sampler(1500, 0)
        return Zone.tell(np.array([a.mean, b.mean]), np.array([[vx, link], [link, vy]]), np.array([s.sample(x), s.sample(y)]), options["level"], True)

    @staticmethod
    def draw(inputs, n, rng, options):
        s = Sampler(max(2000, min(n, MAX_DRAWS // (4 * max(_draw_cost(inputs[0]) + _draw_cost(inputs[1]), 1)))), rng)
        pts = np.array([np.broadcast_to(s.sample(i), s.n) for i in inputs], float)
        return Zone.tell(pts.mean(1), np.cov(pts), pts, options["level"], False)

    @staticmethod
    def tell(mean, cov, pts, level, exact):
        w, v = np.linalg.eigh(cov)
        if w[1] <= 0:
            raise ValueError("La position ne bouge pas : il n'y a pas de zone à dessiner.")
        w = np.maximum(w, 0)
        if exact:
            r = math.sqrt(-2 * math.log(1 - level))
        else:                   # le contour est agrandi jusqu'à contenir la part voulue des tirages
            far = np.sqrt((((v.T @ (pts - mean[:, None])) ** 2) / np.maximum(w, 1e-300)[:, None]).sum(0))
            r = float(np.quantile(far, level))
        t = np.linspace(0, 2 * np.pi, 121)
        edge = mean[:, None] + v @ (np.sqrt(w)[:, None] * r * np.array([np.cos(t), np.sin(t)]))
        big, small = r * math.sqrt(w[1]), r * math.sqrt(w[0])
        angle = math.degrees(math.atan2(v[1, 1], v[0, 1])) % 180
        if exact:               # rayon du cercle qui contient la moitié des positions
            u = (np.random.default_rng(0).standard_normal((200_000, 2)) * np.sqrt(w))
            half = float(np.median(np.hypot(*u.T)))
        else:
            half = float(np.median(np.hypot(*(pts - mean[:, None]))))
        return {"kind": "zone", "value": math.pi * big * small, "report": [
            {"stats": [["Aire", math.pi * big * small], ["Demi-grand axe", big], ["Demi-petit axe", small], ["Inclinaison", f"{angle:.0f}°"]]},
            {"text": f"L'ellipse contient la position {_num(100 * level)} fois sur 100. Une fois sur deux, l'erreur reste sous {_num(half)} (rayon CEP)."},
            chart([line(pts[0][:900], pts[1][:900], "tirages", points=True), line(*edge, f"zone à {_num(100 * level)} %")], "X", ylab="Y", square=True),
            {"text": "Ellipse exacte : les deux coordonnées sont gaussiennes." if exact else "Ellipse centrée sur la moyenne et étirée comme les tirages, agrandie pour contenir la part voulue. Pour un nuage très courbé, ce n'est pas la plus petite zone possible."}]}


def position_zone(x, y, level=0.95):
    """Aire de l'ellipse qui contient la position (x, y) avec la probabilité `level`."""
    if not .01 <= level <= .9999:
        raise ValueError("Part voulue : entre 0,01 et 0,9999.")
    return RV("metric", (as_rv(x), as_rv(y)), kind="zone", options={"level": float(level)})


metrics.TOGETHER |= {"rare": Rare, "zone": Zone}
