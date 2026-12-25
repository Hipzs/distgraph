"""Comparer deux lois complexes A et B (voir versus.py pour les réelles).

Pour décider entre A et B, tout ce que dit z tient dans le rapport des densités fA(z)/fB(z). Souvent, ce rapport ne
dépend que d'un nombre réel t(z) : comparer les lois de t revient alors exactement à comparer celles de z.
Sinon on tire des points, et on les compte dans une grille du plan.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import expit

from . import versus as real
from .laws import Circle, ComplexNormal, ComplexSamples, Continuous, NoisyCircle, Samples

DRAWS = 200_000
CELLS = 64
MAP = 40


def _transform(f, law):
    from .engine import NotExact, _apply
    if isinstance(law, ComplexSamples):
        return Samples({"abs": np.abs, "abs2": lambda z: np.abs(z) ** 2, "real": np.real, "imag": np.imag}[f](law.samples))
    try:
        return _apply(f, law)
    except NotExact:
        return _transform(f, _drawn(law))


def _drawn(law, seed=0):
    return law if isinstance(law, ComplexSamples) else ComplexSamples(law.draw(np.random.default_rng(seed), DRAWS))


def _round(law):
    """La loi est-elle inchangée par toute rotation autour de zéro ?"""
    return isinstance(law, ComplexNormal) and law.mean == 0 or isinstance(law, Circle) and not law.phases \
        or isinstance(law, NoisyCircle) and not law.circle.phases


def _both_normal(a, b):
    return isinstance(a, ComplexNormal) and isinstance(b, ComplexNormal)


def same_normals(a, b):
    return _both_normal(a, b) and bool(np.isclose(a.var, b.var, rtol=1e-9))


def _reduce(a, b):
    """(loi de t(z) sous A, sous B, t, description) quand le rapport des densités ne dépend que de t. Sinon None."""
    if _round(a) and _round(b):
        return _transform("abs2", a), _transform("abs2", b), lambda z: np.abs(z) ** 2, {"by": "module"}
    if not _both_normal(a, b):
        return None
    if same_normals(a, b):
        turn = np.exp(-1j * np.angle(b.mean - a.mean))
        s = (a.var / 2) ** .5
        return *(Continuous.make_normal((l.mean * turn).real, s) for l in (a, b)), lambda z: (z * turn).real, {"by": "direction"}
    c = (b.var * a.mean - a.var * b.mean) / (b.var - a.var)
    if max(abs(l.mean - c) ** 2 / l.var for l in (a, b)) > 1e5:         # variances presque égales : centre à l'infini
        return None
    return *(_transform("abs2", ComplexNormal(l.mean - c, l.var)) for l in (a, b)), lambda z: np.abs(z - c) ** 2, \
        {"by": "center", "center": [float(c.real), float(c.imag)]}


class _Reduced:
    exact = True

    def __init__(self, a, b, found):
        self.a, self.b, self.t, self.how = *map(real._plain, found[:2]), *found[2:]
        self.cells = real._cells(self.a, self.b)
        with np.errstate(all="ignore"):
            self.score = np.log(self.cells[0]) - np.log(self.cells[1])
        self.pair = a, b

    def kl(self):
        a, b = self.pair
        if _both_normal(a, b):
            return float(np.log(b.var / a.var) + (a.var + abs(a.mean - b.mean) ** 2) / b.var - 1)
        return real._kl(self.a, self.b, *self.cells)

    def posterior(self, z, prior):
        return real._posterior(self.a, self.b, np.round(self.t(z), 10), prior)


class _Grid:
    """La première moitié des tirages apprend où A est plus dense que B, la seconde mesure : sans cela, le hasard gonflerait les écarts."""
    exact, how = False, {"by": "grid"}

    def __init__(self, a, b):
        a, b = _drawn(a, 1).samples, _drawn(b, 2).samples
        both = np.concatenate([a, b])
        self.edges = []
        for v in (both.real, both.imag):
            lo, hi = np.quantile(v, [.0005, .9995])
            pad = .03 * (hi - lo) or 1.0
            self.edges.append(np.linspace(lo - pad, hi + pad, CELLS + 1))
        from scipy.ndimage import gaussian_filter
        learn, self.cells = [], []
        for z in (a, b):
            half = len(z) // 2
            learn.append(gaussian_filter(self._count(z[:half]), 1, mode="nearest"))
            self.cells.append(self._count(z[half:]).ravel())
        self.least = 1 / (min(len(a), len(b)) // 2)
        self.pa, self.pb = learn
        self.table = np.log(self.pa + self.least / 10) - np.log(self.pb + self.least / 10)
        self.score, self.cells = self.table.ravel(), np.array(self.cells)

    def _where(self, z):
        return tuple(np.clip(np.searchsorted(e, v, side="right") - 1, 0, CELLS - 1) for e, v in zip(self.edges, (np.real(z), np.imag(z))))

    def _count(self, z):
        i, j = self._where(z)
        return np.bincount(i * CELLS + j, minlength=CELLS ** 2).reshape(CELLS, CELLS) / len(z)

    def kl(self):
        if self.pa[self.pb < self.least / 10].sum() > .1:
            raise ValueError(real.IMPOSSIBLE)
        return max(float((self.pa * self.table).sum()), 0.0)

    def posterior(self, z, prior):
        at = self._where(z)
        ratio = np.where(self.pa[at] + self.pb[at] > 3 * self.least, self.table[at], np.nan)
        inside = (np.real(z) >= self.edges[0][0]) & (np.real(z) <= self.edges[0][-1]) & (np.imag(z) >= self.edges[1][0]) & (np.imag(z) <= self.edges[1][-1])
        ratio = np.where(inside, ratio, np.nan)
        return expit(ratio + np.log(prior) - np.log1p(-prior)), ratio


def _model(a, b):
    found = _reduce(a, b)
    return _Reduced(a, b, found) if found else _Grid(a, b)


def _map(m, a, b, prior, *more):
    """Probabilité de A sur une grille du plan, pour le fond du graphique."""
    z = np.concatenate([a.points(400), b.points(400), np.array(more, complex)])
    lo, hi = np.array([z.real.min(), z.imag.min()]), np.array([z.real.max(), z.imag.max()])
    side = max(*(hi - lo), 1e-9) * 1.06
    lo = (lo + hi - side) / 2
    at = (np.arange(MAP) + .5) / MAP * side
    p, _ = m.posterior(lo[0] + at[None, :] + 1j * (lo[1] + at[:, None]), prior)
    return {"x": float(lo[0]), "y": float(lo[1]), "side": float(side), "n": MAP,
            "p": [None if np.isnan(v) else round(float(v), 3) for v in p.ravel()]}


def _best_direction(a, b, measure):
    """(lois projetées, angle) dans la direction du plan où A et B diffèrent le plus."""
    if _both_normal(a, b):              # l'écart croît avec la distance des moyennes projetées
        angle = float(np.angle(b.mean - a.mean)) if a.mean != b.mean else 0.0
        return *(Continuous.make_normal((l.mean * np.exp(-1j * angle)).real, (l.var / 2) ** .5) for l in (a, b)), angle
    if _round(a) and _round(b):
        return _transform("real", a), _transform("real", b), 0.0
    za, zb = _drawn(a, 1).samples, _drawn(b, 2).samples
    seen = lambda z, t: Samples((z * np.exp(-1j * t)).real)
    angle = max(np.arange(36) * np.pi / 36, key=lambda t: real.distance(seen(za[:10_000], t), seen(zb[:10_000], t), measure)["value"])
    return seen(za, angle), seen(zb, angle), float(angle)


def distance(a, b, measure="ks"):
    if measure in ("ks", "w1"):
        pa, pb, angle = _best_direction(a, b, measure)
        return real.distance(pa, pb, measure) | {"angle": angle}, pa.exact and pb.exact
    m = _model(a, b)
    if measure == "kl":
        return {"measure": measure, "value": m.kl(), "floor": 0.0, **m.how}, m.exact
    pa, pb = m.cells
    value = np.abs(pa - pb).sum() / 2 if m.exact else pa[m.score > 0].sum() - pb[m.score > 0].sum()
    return {"measure": measure, "value": float(np.clip(value, 0, 1)), "floor": 0.0 if m.exact else float((2 * m.least) ** .5), **m.how}, m.exact


def separability(a, b):
    """Courbe ROC de la meilleure règle possible : « c'est B là où B est plus dense que A, à un facteur près »."""
    m = _model(a, b)
    keep = m.cells.sum(0) > 0
    (pa, pb), score = m.cells[:, keep], m.score[keep]
    _, group = np.unique(np.round(score, 9), return_inverse=True)          # score croissant : B d'abord
    pa, pb = np.bincount(group, weights=pa), np.bincount(group, weights=pb)
    x, y = (np.concatenate([[0.0], np.cumsum(p)]).clip(0, 1) for p in (pa, pb))
    x[-1] = y[-1] = 1
    i = int((y - x).argmax())
    along = np.concatenate([[0.0], np.cumsum(np.diff(x) + np.diff(y))])
    take = np.unique(np.searchsorted(along, np.linspace(0, along[-1], 160)).clip(0, len(x) - 1))
    return {"value": float(np.diff(x) @ (y[1:] + y[:-1]) / 2), "x": x[take].tolist(), "y": y[take].tolist(),
            "best": {"wrong": float(x[i]), "right": float(y[i]), "x": float(x[i]), "y": float(y[i])},
            "error": float((1 - (y[i] - x[i])) / 2), "map": _map(m, a, b, .5), **m.how}, m.exact


def quantiles(a, b, part="abs"):
    pa, pb = _transform(part, a), _transform(part, b)
    return real.quantiles(pa, pb) | {"part": part}, pa.exact and pb.exact


def likelihood(a, b, x=0.0, prior=.5):
    m, x = _model(a, b), complex(x)
    value, ratio = (float(v) for v in m.posterior(np.array(x), prior))
    if np.isnan(value):
        raise ValueError("Ni A ni B ne donnent cette valeur, ou presque jamais : choisis-en une autre.")
    pa, pb = m.cells
    pick = m.score + np.log(prior) - np.log1p(-prior) > 0
    return {"value": value, "ratio": float(np.exp(ratio)) if ratio < 700 else None, "at": x.real, "at_im": x.imag, "prior": float(prior),
            "error": float(prior * pa[~pick].sum() + (1 - prior) * pb[pick].sum()), "map": _map(m, a, b, prior, x), **m.how}, m.exact


# --- test sur échantillons -----------------------------------------------------------
def _hotelling(n, effect, alpha):
    """Puissance exacte du test de Hotelling entre deux gaussiennes circulaires de même variance (Fisher décentrée)."""
    df, nc = 2 * n - 3, n * effect
    c = stats.f.ppf(1 - alpha, 2, df)
    with np.errstate(all="ignore"):
        p = stats.ncf.sf(c, 2, df, nc)
    return np.where(np.isfinite(p), np.clip(p, 0, 1), stats.ncx2.sf(2 * c, 2, nc))


def rejects(za, zb, alpha):
    """Test de Hotelling, ligne par ligne : les moyennes (partie réelle, partie imaginaire) diffèrent-elles ?"""
    n = za.shape[1]
    d = za.mean(1) - zb.mean(1)
    u = np.concatenate([za - za.mean(1, keepdims=True), zb - zb.mean(1, keepdims=True)], axis=1)
    xx, yy, xy = ((p * q).sum(1) / (2 * n - 2) for p, q in ((u.real, u.real), (u.imag, u.imag), (u.real, u.imag)))
    with np.errstate(all="ignore"):
        t2 = n / 2 * (yy * d.real ** 2 - 2 * xy * d.real * d.imag + xx * d.imag ** 2) / (xx * yy - xy ** 2)
    return np.nan_to_num(t2) * (2 * n - 3) / (2 * (2 * n - 2)) > stats.f.ppf(1 - alpha, 2, 2 * n - 3)


def power(a, b, test="means", **options):
    if test != "means":                 # l'ordre n'existe pas dans le plan : ces tests portent sur les modules
        return real.power(_transform("abs", a), _transform("abs", b), test=test, **options), False
    exact = same_normals(a, b)
    closed = (lambda m: _hotelling(np.asarray(m, float), abs(a.mean - b.mean) ** 2 / a.var, options["alpha"])) if exact else None
    return real.power(a, b, test=test, closed=closed, **options), exact


KINDS = {"distance": distance, "roc": separability, "qq": quantiles, "likelihood": likelihood, "power": power}


def compute(kind, a, b, params):
    detail, exact = KINDS[kind](a, b, **params)
    return {"kind": kind, "complex": True, **detail}, bool(exact and a.exact and b.exact)
