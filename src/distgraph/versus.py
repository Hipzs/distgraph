"""Comparer deux lois A et B : écart, séparabilité (ROC), quantiles, vraisemblance, test sur échantillons.

Chaque fonction de KINDS reçoit deux lois (exactes ou simulées) et rend un dictionnaire : `value`, le nombre
qui sort du bloc, et de quoi tracer le graphique. Tout passe par les répartitions : une même formule traite
les lois discrètes, continues, mixtes et simulées. Les lois complexes sont dans plane.py.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import expit, gammaln, ndtr

from .laws import ComplexLaw, ComplexSamples, Continuous, Discrete, Samples, _num

MEASURES = {"ks": "Kolmogorov", "tv": "variation totale", "w1": "Wasserstein", "kl": "Kullback-Leibler"}
TESTS = {"means": "moyennes (Student)", "ranks": "rangs (Mann-Whitney)", "cdfs": "cumuls (Kolmogorov)"}
IMPOSSIBLE = ("Écart infini : A peut prendre des valeurs que B ne prend jamais, ou presque jamais. "
              "Échange A et B, ou choisis une autre mesure.")
MAX_N = 2000


def _plain(law):
    """Des tirages qui ne prennent que quelques valeurs sont traités comme une loi discrète."""
    if isinstance(law, Samples):
        v, n = np.unique(np.round(law.samples, 10), return_counts=True)
        if len(v) <= 300:
            return Discrete(v, n / n.sum())
    return law


def _before(x):
    return np.nextafter(x, -np.inf)


def _points(law, k=700):
    """Points serrés en probabilité, jusque dans les queues. Les sauts sont encadrés."""
    if isinstance(law, Discrete):
        return np.concatenate([_before(law.values), law.values])
    if isinstance(law, Samples):
        return law.samples
    q = np.unique(law.quantile(expit(np.linspace(-27, 27, k))))
    if len(q) < 2:
        return np.concatenate([_before(q), q])
    fine = (q[:-1, None] + np.diff(q)[:, None] * np.arange(8) / 8).ravel()
    return np.concatenate([fine, _before(q), q])


def _grid(a, b):
    x = np.unique(np.concatenate([_points(a), _points(b)]))
    return x[np.isfinite(x)]


def _cells(a, b):
    """(pa, pb) : probabilités de A et de B sur un même découpage, assez fin pour remplacer les densités."""
    if isinstance(a, Discrete) and isinstance(b, Discrete):
        v = np.union1d(a.values, b.values)
        out = np.zeros((2, len(v)))
        out[0, np.searchsorted(v, a.values)], out[1, np.searchsorted(v, b.values)] = a.probs, b.probs
        return out
    sizes = [len(l.samples) for l in (a, b) if isinstance(l, Samples)]
    if sizes:           # trop de cases, et le hasard des tirages passerait pour un écart
        levels = np.arange(1, k := int(np.clip(min(sizes) ** 0.3, 8, 40))) / k
        x = np.unique(np.concatenate([l.quantile(levels) for l in (a, b)]))
        jumps = [l.values for l in (a, b) if isinstance(l, Discrete)]
        x = np.unique(np.concatenate([x, *jumps, *map(_before, jumps)]))
    else:
        x = _grid(a, b)
    return np.array([np.diff(np.concatenate([[0.0], l.cdf(x), [1.0]])).clip(0) for l in (a, b)])


def _spread(a, b):
    """Variance ajoutée par la simulation : 1/n pour chaque loi simulée."""
    return sum(1 / len(l.samples) for l in (a, b) if isinstance(l, Samples))


# --- écart --------------------------------------------------------------------
def distance(a, b, measure="ks"):
    noise, a, b = _spread(a, b), _plain(a), _plain(b)
    out = {"measure": measure}
    if measure in ("ks", "w1"):
        x = _grid(a, b)
        fa, fb = a.cdf(x), b.cdf(x)
        gap = np.abs(fa - fb)
        if measure == "ks":
            i = int(gap.argmax())
            for _ in range(3 if isinstance(a, Continuous) and isinstance(b, Continuous) else 0):         # le point exact, pas celui de la grille
                x = np.linspace(x[max(i - 1, 0)], x[min(i + 1, len(x) - 1)], 41)
                fa, fb = a.cdf(x), b.cdf(x)
                gap = np.abs(fa - fb)
                i = int(gap.argmax())
            jump = next((float(l.values[k]) for l in (a, b) if isinstance(l, Discrete)
                         for k in [int(np.searchsorted(l.values, x[i], side="right"))] if k < len(l.values) and x[i] == _before(l.values[k])), None)
            return out | {"value": float(gap[i]), "at": float(x[i]) if jump is None else jump, "before": jump is not None, "fa": float(fa[i]), "fb": float(fb[i]),
                          "floor": 1.36 * noise ** .5}
        if not (np.isfinite(a.mean) and np.isfinite(b.mean)):
            raise ValueError("Une des moyennes est infinie : cette distance aussi. Choisis une autre mesure.")
        if a.exact and b.exact and getattr(a, "normal", None) and getattr(b, "normal", None) and np.isclose(a.std, b.std, rtol=1e-12):
            return out | {"value": abs(a.mean - b.mean), "floor": 0.0}
        dx = np.diff(x)
        steps = all(isinstance(l, (Discrete, Samples)) for l in (a, b))
        value = float(gap[:-1] @ dx if steps else (gap[:-1] + gap[1:]) @ dx / 2)
        return out | {"value": value, "floor": float(.8 * np.sqrt(noise * fa * (1 - fa))[:-1] @ dx)}
    pa, pb = _cells(a, b)
    if measure == "kl":
        try:
            return out | {"value": _kl(a, b, pa, pb, noise), "floor": len(pa) * noise / 2}
        except ValueError:
            try:
                _kl(b, a, pb, pa, noise)
            except ValueError:          # échanger ne servirait à rien
                raise ValueError("Écart infini, dans les deux sens : chaque loi prend des valeurs que l'autre ne prend jamais. Choisis une autre mesure.") from None
            raise
    return out | {"value": float(np.abs(pa - pb).sum() / 2), "floor": float(.4 * np.sqrt(noise * (pa + pb) / 2).sum())}


def _kl(a, b, pa, pb, noise=0):
    na, nb = getattr(a, "normal", None), getattr(b, "normal", None)
    if na and nb:
        (m, s), (n, t) = na, nb
        return float(np.log(t / s) + (s * s + (m - n) ** 2) / (2 * t * t) - .5)
    ga, gb = getattr(a, "gamma", None), getattr(b, "gamma", None)
    if ga and gb:
        from scipy.special import digamma
        (k, s), (l, t) = ga, gb
        return float((k - l) * digamma(k) - gammaln(k) + gammaln(l) + l * np.log(t / s) + k * (s / t - 1))
    if noise:           # des valeurs rares pour B manquent dans ses tirages : on réunit ces cases à leur voisine
        rare = pb < 5 * noise
        if pa[rare].sum() > .1:
            raise ValueError(IMPOSSIBLE)
        kept = np.flatnonzero(~rare)
        near = np.abs(np.arange(len(pb))[:, None] - kept).argmin(1)
        pa, pb = (np.bincount(near, weights=p, minlength=len(kept)) for p in (pa, pb))
    seen = pa > 1e-12
    if (pb[seen] <= 1e-15).any():
        raise ValueError(IMPOSSIBLE)
    return max(float(pa[seen] @ np.log(pa[seen] / pb[seen])), 0.0)


# --- séparabilité ---------------------------------------------------------------
def separability(a, b):
    """Courbe ROC de la règle « c'est B si x dépasse s », aire dessous, et meilleur seuil."""
    a, b = _plain(a), _plain(b)
    x = _grid(a, b)
    fa, fb = a.cdf(x), b.cdf(x)
    if getattr(a, "normal", None) and getattr(b, "normal", None):
        area = float(ndtr((b.mean - a.mean) / np.hypot(a.std, b.std)))
    else:           # P(B > A) + P(B = A) / 2
        ea, eb = (np.concatenate([[0.0], f, [1.0]]) for f in (fa, fb))
        area = float(np.diff(ea) @ (1 - (eb[1:] + eb[:-1]) / 2))
    i = int(np.abs(fa - fb).argmax())
    above = bool(fa[i] >= fb[i])           # B est-il du côté des grandes valeurs ?
    px, py = np.concatenate([[1.0], 1 - fa, [0.0]])[::-1], np.concatenate([[1.0], 1 - fb, [0.0]])[::-1]
    # Des points régulièrement espacés le long de la courbe, sauts compris.
    along = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(px)) + np.abs(np.diff(py)))])
    keep = np.unique(np.searchsorted(along, np.linspace(0, along[-1], 160)).clip(0, len(px) - 1))
    if len(np.unique(np.round(px, 12))) + len(np.unique(np.round(py, 12))) < 300:
        keep = np.unique(np.stack([px, py]).round(12), axis=1, return_index=True)[1]
        keep.sort()
    wrong, right = (1 - fa[i], 1 - fb[i]) if above else (fa[i], fb[i])
    return {"value": area, "x": px[keep].tolist(), "y": py[keep].tolist(),
            "best": {"s": float(x[i]), "above": above, "wrong": float(wrong), "right": float(right),
                     "x": float(1 - fa[i]), "y": float(1 - fb[i])},
            "error": float((1 - abs(fa[i] - fb[i])) / 2)}


# --- quantiles --------------------------------------------------------------------
def quantiles(a, b):
    """Quantiles de B contre ceux de A. `value` : leur corrélation, 1 quand B = pente·A + décalage en loi."""
    p = (np.arange(200) + .5) / 200
    qa, qb = a.quantile(p), b.quantile(p)
    if np.ptp(qa) == 0 or np.ptp(qb) == 0:
        raise ValueError("Une des deux entrées est presque toujours égale à la même valeur : ses quantiles sont tous confondus.")
    if a.exact and b.exact:          # sur toute la loi, queues comprises, et pas seulement sur les points du dessin
        if not (np.isfinite(a.std) and np.isfinite(b.std)):
            raise ValueError("Une des deux lois a un écart-type infini : cette corrélation n'existe pas. Compare plutôt les lois avec « Distance entre deux lois ».")
        t, w = np.polynomial.legendre.leggauss(8)
        ends = np.linspace(-33, 33, 265)
        half = np.diff(ends)[:, None] / 2
        t, w = (ends[:-1, None] + half * (1 + t)).ravel(), (half * w).ravel()
        u = expit(t)
        w = w * u * expit(-t)
        w /= w.sum()
        fa, fb = np.asarray(a.quantile(u), float), np.asarray(b.quantile(u), float)
        da, db = fa - w @ fa, fb - w @ fb
        sa, sb = np.sqrt(w @ da ** 2), np.sqrt(w @ db ** 2)
        slope, shift, value = float(sb / sa), float(w @ fb - sb / sa * (w @ fa)), float(w @ (da * db) / (sa * sb))
    else:
        slope = float(qb.std() / qa.std())
        shift, value = float(qb.mean() - slope * qa.mean()), float(np.corrcoef(qa, qb)[0, 1])
    return {"value": min(value, 1.0), "p": p.tolist(), "x": qa.tolist(), "y": qb.tolist(),
            "slope": slope, "shift": shift}


# --- vraisemblance ------------------------------------------------------------------
def _mass(law, x):
    if isinstance(law, Samples):
        return np.zeros(np.shape(x))
    return law.cdf(x) - law.cdf(_before(x))


def _log_density(law, x):
    if isinstance(law, Discrete):
        return np.full(np.shape(x), -np.inf)
    if getattr(law, "normal", None):
        return stats.norm.logpdf(x, *law.normal)
    if getattr(law, "gamma", None):
        return stats.gamma.logpdf(x, law.gamma[0], scale=law.gamma[1])
    q = law.quantile(np.array([.25, .75, .001, .999]))
    width = q[1] - q[0] or q[3] - q[2]
    if isinstance(law, Samples):
        n = len(law.samples)
        h, lo, hi, least = width * n ** -.2, law.samples[0], law.samples[-1], 10 / n
    else:
        h, lo, hi, least = width * 1e-3, law.lo, law.hi, 1e-12
    l, r = np.maximum(x - h, lo), np.minimum(x + h, hi)
    with np.errstate(all="ignore"):
        p = np.where(r > l, law.cdf(r) - law.cdf(l), 0)
        return np.where(p > least, np.log(p / (r - l)), -np.inf)


def _posterior(a, b, x, prior):
    """(P(A | x), log du rapport A/B). nan là où ni A ni B ne donnent x."""
    ma, mb = _mass(a, x), _mass(b, x)
    solid = (ma > 1e-9) | (mb > 1e-9)           # une masse ponctuelle l'emporte sur toute densité
    with np.errstate(all="ignore"):
        la = np.where(solid, np.log(np.where(ma > 1e-9, ma, 0)), _log_density(a, x))
        lb = np.where(solid, np.log(np.where(mb > 1e-9, mb, 0)), _log_density(b, x))
        ratio = la - lb
        return expit(ratio + np.log(prior) - np.log1p(-prior)), ratio


def likelihood(a, b, x=0.0, prior=0.5):
    """Probabilité que la valeur x vienne de A plutôt que de B, et erreur de la meilleure règle possible."""
    a, b = _plain(a), _plain(b)
    value, ratio = (float(v) for v in _posterior(a, b, np.array(float(x)), prior))
    if np.isnan(value):
        raise ValueError("Ni A ni B ne donnent cette valeur x, ou presque jamais : choisis-en une autre.")
    discrete = isinstance(a, Discrete) and isinstance(b, Discrete)
    if discrete and len(np.union1d(a.values, b.values)) <= 300:
        xs = np.union1d(a.values, b.values)
    else:
        discrete = False
        ends = np.concatenate([l.quantile(np.array([.001, .999])) for l in (a, b)])
        xs = np.linspace(ends.min(), ends.max(), 241)
    ys, _ = _posterior(a, b, xs, prior)
    ok = ~np.isnan(ys)
    xs, ys = xs[ok], ys[ok]
    pa, pb = _cells(a, b)
    return {"value": value, "ratio": _num(np.exp(min(ratio, 700))) if ratio < 700 else None, "at": float(x), "prior": float(prior),
            "mixed": isinstance(a, Discrete) != isinstance(b, Discrete),
            "x": xs.tolist(), "y": ys.tolist(), "bars": discrete, "error": float(np.minimum(prior * pa, (1 - prior) * pb).sum())}


# --- test sur échantillons ----------------------------------------------------------
def _drawer(law):
    """Une fonction (rng, forme) -> tirages indépendants de cette loi."""
    if isinstance(law, ComplexLaw) and not isinstance(law, ComplexSamples):
        return lambda rng, size: law.draw(rng, size[0] * size[1]).reshape(size)
    if isinstance(law, Discrete):
        c = np.cumsum(law.probs)
        return lambda rng, size: law.values[np.minimum(np.searchsorted(c, rng.random(size), side="right"), len(c) - 1)]
    if isinstance(law, (Samples, ComplexSamples)):
        return lambda rng, size: law.samples[rng.integers(len(law.samples), size=size)]
    if getattr(law, "normal", None):
        return lambda rng, size: rng.normal(*law.normal, size)
    if getattr(law, "gamma", None):
        return lambda rng, size: rng.gamma(*law.gamma, size)
    t = np.linspace(-18, 18, 4001)          # réciproque de la répartition, tabulée jusqu'à 1e-8
    q = law.quantile(expit(t))

    def draw(rng, size):
        u = rng.random(size)
        with np.errstate(divide="ignore"):
            return np.interp(np.log(u) - np.log1p(-u), t, q)
    return draw


def _ks_limit(n, alpha):
    """Plus petit h tel que P(écart ≥ h/n) ≤ alpha quand les deux échantillons ont la même loi (loi exacte)."""
    def tail(h):
        k = np.arange(1, n // h + 1)
        return 2 * ((-1.0) ** (k - 1) @ np.exp(2 * gammaln(n + 1) - gammaln(n - k * h + 1) - gammaln(n + k * h + 1)))
    lo, hi = 0, n + 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        lo, hi = (lo, m) if tail(m) <= alpha else (m, hi)
    return hi


def _rejects(xa, xb, test, alpha):
    """Pour chaque ligne : le test voit-il une différence ?"""
    n = xa.shape[1]
    if np.iscomplexobj(xa):
        from .plane import rejects
        return rejects(xa, xb, alpha)
    if test == "means":
        gap = np.abs(xa.mean(1) - xb.mean(1))
        return gap > stats.t.ppf(1 - alpha / 2, 2 * n - 2) * np.sqrt((xa.var(1, ddof=1) + xb.var(1, ddof=1)) / n)
    both = np.concatenate([xa, xb], axis=1)
    if test == "ranks":
        r = stats.rankdata(both, axis=1) - (2 * n + 1) / 2
        return np.abs(r[:, :n].sum(1)) > stats.norm.ppf(1 - alpha / 2) * np.sqrt((r ** 2).sum(1) * n / (2 * (2 * n - 1)))
    order = np.argsort(both, axis=1)
    v = np.take_along_axis(both, order, axis=1)
    walk = np.abs(np.cumsum(np.where(order < n, 1, -1), axis=1))
    walk[:, :-1][v[:, 1:] == v[:, :-1]] = 0         # des valeurs égales avancent ensemble
    return walk.max(1) >= _ks_limit(n, alpha)


def _student(n, effect, alpha):
    """Puissance exacte du test de Student entre deux normales de même écart-type (Student décentrée)."""
    df, nc = 2 * n - 2, effect * np.sqrt(n / 2)
    c = stats.t.ppf(1 - alpha / 2, df)
    with np.errstate(all="ignore"):
        p = stats.nct.sf(c, df, nc) + np.nan_to_num(stats.nct.cdf(-c, df, nc))
    return np.where(np.isfinite(p), np.clip(p, 0, 1), ndtr(nc - c))


def same_normals(a, b):
    return bool(getattr(a, "normal", None) and getattr(b, "normal", None) and np.isclose(a.std, b.std, rtol=1e-9))


def power(a, b, n=30, alpha=0.05, goal=0.9, test="means", closed=None):
    """Probabilité que le test voie une différence avec n mesures de chaque, et n nécessaire pour `goal`."""
    n = int(n)
    out = {"n": n, "alpha": float(alpha), "goal": float(goal), "test": test}
    if closed:
        f = closed
        value, need = float(f(n)), None
        if float(f(2)) >= goal:
            need = 2
        elif float(f(1e7)) >= goal:
            lo, hi = 2, 10 ** 7
            while hi - lo > 1:
                m = (lo + hi) // 2
                lo, hi = (lo, m) if f(m) >= goal else (m, hi)
            need = hi
        last = max(n * 2, min(need or 0, 50 * n) * 1.3, 20)
        x = np.unique(np.round(np.geomspace(2, last, 80)))
        return out | {"value": value, "stderr": 0.0, "need": need, "x": x.tolist(), "y": f(x).tolist()}
    a, b = _plain(a), _plain(b)
    da, db, rng = _drawer(a), _drawer(b), np.random.default_rng(1)

    def run(m, budget):
        r = int(np.clip(budget // m, 200, 4000))
        return float(_rejects(da(rng, (r, m)), db(rng, (r, m)), test, alpha).mean()), r
    value, r = run(n, 600_000)
    xs, ys = [n], [value]
    for m in np.unique(np.round(np.geomspace(2, MAX_N, 16)).astype(int)):
        if m != n:
            xs.append(int(m))
            ys.append(run(m, 150_000)[0])
        if m > 1.5 * n and ys[-1] > max(.98, goal):
            break
    order = np.argsort(xs)
    x, y = np.array(xs, float)[order], np.array(ys)[order]
    up = np.maximum.accumulate(y)
    need, i = None, int(np.argmax(up >= goal))
    if up[i] >= goal:
        need = x[0] if not i else np.exp(np.interp(goal, up[i - 1:i + 1], np.log(x[i - 1:i + 1])))
        need = int(np.ceil(need))
    return out | {"value": value, "stderr": float(np.sqrt(value * (1 - value) / r)), "runs": r, "need": need,
                  "x": x.tolist(), "y": y.tolist()}


KINDS = {"distance": distance, "roc": separability, "qq": quantiles, "likelihood": likelihood, "power": power}


def compute(kind, a, b, params):
    """(détail, exact ?). `exact` : aucune simulation, ni dans A, ni dans B, ni dans le calcul."""
    if isinstance(a, ComplexLaw):
        from .plane import compute as in_plane
        return in_plane(kind, a, b, params)
    exact = a.exact and b.exact
    params = {k: v for k, v in params.items() if k != "part"}            # ne sert qu'aux complexes
    if kind == "likelihood":
        params["x"] = np.real(params["x"])
    if kind == "power":
        closed = None
        if exact and params["test"] == "means" and same_normals(a, b):
            closed = lambda m: _student(np.asarray(m, float), abs(a.mean - b.mean) / a.std, params["alpha"])
        return {"kind": kind, **power(a, b, **params, closed=closed)}, closed is not None
    return {"kind": kind, **KINDS[kind](a, b, **params)}, exact
