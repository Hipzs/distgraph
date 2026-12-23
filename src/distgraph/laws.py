"""Représentations d'une loi : discrète, continue (par sa répartition), ou simulée."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, gammainc

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
MAX_BARS = 300
BINS = 120


def _num(x):
    x = float(x)
    return x if np.isfinite(x) else None


class Law:
    exact = True

    def summary(self):
        q = self.quantile(np.array(QUANTILES))
        return {
            "exact": self.exact,
            "mean": _num(self.mean),
            "std": _num(self.std),
            "quantiles": [[p, _num(v)] for p, v in zip(QUANTILES, q)],
            "plot": self.plot(),
        }


def _bars(values, probs):
    return {"kind": "bars", "x": values.tolist(), "y": probs.tolist(),
            "cdf": np.minimum(np.cumsum(probs), 1).tolist()}


def _histogram(values, weights, atom=0.01):
    """Densité par intervalle, sur la partie centrale (99,9 %) de la loi."""
    c = np.cumsum(weights)
    lo = values[np.searchsorted(c, 0.0005)]
    hi = values[min(np.searchsorted(c, 0.9995), len(values) - 1)]
    # Une masse ponctuelle (ex. max(X, 0)) écraserait l'histogramme : on la sort.
    heavy = weights > atom
    atoms = [[float(v), float(w)] for v, w in zip(values[heavy], weights[heavy])]
    h, edges = np.histogram(values[~heavy], bins=BINS, range=(lo, hi), weights=weights[~heavy])
    width = edges[1] - edges[0]
    cdf = c[np.clip(np.searchsorted(values, edges[1:], side="right") - 1, 0, len(c) - 1)]
    return {"kind": "histogram", "x": ((edges[1:] + edges[:-1]) / 2).tolist(), "width": width,
            "y": (h / width).tolist(), "cdf": np.minimum(cdf, 1).tolist(), "atoms": atoms}


class Discrete(Law):
    def __init__(self, values, probs):
        v = np.round(np.asarray(values, float).ravel(), 10) + 0.0
        p = np.asarray(probs, float).ravel()
        v, inv = np.unique(v, return_inverse=True)
        p = np.bincount(inv.ravel(), weights=p, minlength=len(v))
        keep = p > 0
        self.values, self.probs = v[keep], p[keep] / p.sum()

    @classmethod
    def point(cls, x):
        return cls([x], [1.0])

    @property
    def is_point(self):
        return len(self.values) == 1

    @property
    def mean(self):
        return float(self.values @ self.probs)

    @property
    def std(self):
        return float(np.sqrt(((self.values - self.mean) ** 2) @ self.probs))

    def cdf(self, x):
        c = np.concatenate([[0.0], np.cumsum(self.probs)])
        return np.minimum(c[np.searchsorted(self.values, x, side="right")], 1.0)

    def sf_ge(self, x):
        return float(self.probs[self.values >= x].sum())

    def quantile(self, p):
        i = np.searchsorted(np.cumsum(self.probs), np.asarray(p) - 1e-12)
        return self.values[np.minimum(i, len(self.values) - 1)]

    def plot(self):
        if len(self.values) <= MAX_BARS:
            return _bars(self.values, self.probs)
        keep = (np.cumsum(self.probs) > 1e-6) & (np.cumsum(self.probs[::-1])[::-1] > 1e-6)
        if keep.sum() <= MAX_BARS:
            return _bars(self.values[keep], self.probs[keep])
        return _histogram(self.values, self.probs)


class Continuous(Law):
    """Loi continue définie par sa fonction de répartition F (vectorisée).

    `cost` compte les évaluations élémentaires cachées dans F, pour ne pas
    empiler des mélanges de mélanges à l'infini.
    """

    def __init__(self, F, lo, hi, *, mean=None, std=None, normal=None, gamma=None, cost=1):
        self.F, self.lo, self.hi, self.cost = F, float(lo), float(hi), cost
        self._mean, self._std = mean, std
        self.normal, self.gamma = normal, gamma   # (mu, sigma) ; (forme, échelle)
        self._grid = None

    @classmethod
    def make_normal(cls, mu, sigma):
        from scipy.special import ndtr
        return cls(lambda x: ndtr((np.asarray(x, float) - mu) / sigma), -np.inf, np.inf,
                   mean=mu, std=sigma, normal=(mu, sigma))

    @classmethod
    def make_gamma(cls, shape, scale):
        return cls(lambda x: gammainc(shape, np.maximum(x, 0) / scale), 0, np.inf,
                   mean=shape * scale, std=np.sqrt(shape) * scale, gamma=(shape, scale))

    @classmethod
    def from_scipy(cls, d):
        lo, hi = d.support()
        return cls(d.cdf, lo, hi, mean=float(d.mean()), std=float(d.std()))

    def cdf(self, x):
        return np.clip(self.F(np.asarray(x, float)), 0, 1)

    def sf_ge(self, x):
        return float(1 - self.cdf(x))

    def quantile(self, p):
        p = np.asarray(p, float)
        lo, hi = self._bracket()
        a, b = np.full(p.shape, lo), np.full(p.shape, hi)
        for _ in range(100):
            m = (a + b) / 2
            below = self.cdf(m) < p
            a, b = np.where(below, m, a), np.where(below, b, m)
        return (a + b) / 2

    def _bracket(self):
        lo, hi = self.lo, self.hi
        if not np.isfinite(lo):
            lo = -1.0 if not np.isfinite(hi) else hi - 1
            while self.cdf(lo) > 1e-13 and lo > -1e200:
                lo = lo * 2 if lo < -1 else lo - 2
        if not np.isfinite(hi):
            hi = max(1.0, lo + 1)
            while self.cdf(hi) < 1 - 1e-13 and hi < 1e200:
                hi = hi * 2 if hi > 1 else hi + 2
        return lo, hi

    def _moments(self):
        if self._mean is not None:
            return self._mean, self._std
        if self._grid is None:
            # Intégration par parties de F (Gauss-Legendre), sur des intervalles
            # serrés en probabilité pour bien suivre les queues (nombre impair de
            # bornes : la médiane, où g saute, doit en être une).
            q = np.unique(self.quantile(expit(np.linspace(-27, 27, 221))))
            c, q25, q75 = self.quantile(np.array([0.5, 0.25, 0.75]))
            t, w = np.polynomial.legendre.leggauss(8)
            half = np.diff(q)[:, None] / 2
            y = (q[:-1, None] + half + half * t).ravel()
            w = (half * w).ravel()
            F = self.cdf(y)
            g = np.where(y >= c, 1 - F, -F)
            y = y - c
            m1, m2 = w @ g, w @ (2 * y * g)
            var = max(m2 - m1 ** 2, 0.0)
            # Queue trop lourde : le moment n'existe pas, ou n'est pas fiable.
            edge = np.abs(q - c).max()
            mean = m1 + c if edge * 2e-12 < 1e-3 * (q75 - q25) else np.nan
            std = np.sqrt(var) if edge ** 2 * 2e-12 < 1e-2 * var else np.nan
            self._grid = float(mean), float(std)
        return self._grid

    @property
    def mean(self):
        return self._moments()[0]

    @property
    def std(self):
        return self._moments()[1]

    def plot(self):
        lo, hi = self.quantile(np.array([0.001, 0.999]))
        e = np.linspace(lo, hi, 201)
        F = self.cdf(e)
        return {"kind": "density", "x": ((e[1:] + e[:-1]) / 2).tolist(), "width": e[1] - e[0],
                "y": (np.diff(F) / (e[1] - e[0])).tolist(),
                "cdf": ((F[1:] + F[:-1]) / 2).tolist(), "atoms": []}


class Samples(Law):
    exact = False

    def __init__(self, samples):
        self.samples = np.sort(np.asarray(samples, float))

    @property
    def mean(self):
        return float(self.samples.mean())

    @property
    def std(self):
        return float(self.samples.std())

    def cdf(self, x):
        return np.searchsorted(self.samples, x, side="right") / len(self.samples)

    def sf_ge(self, x):
        return float(1 - np.searchsorted(self.samples, x, side="left") / len(self.samples))

    def quantile(self, p):
        return np.quantile(self.samples, p, method="inverted_cdf")

    def summary(self):
        return super().summary() | {"n": len(self.samples),
                                    "stderr": _num(self.std / np.sqrt(len(self.samples)))}

    def plot(self):
        v, n = np.unique(np.round(self.samples, 10), return_counts=True)
        p = n / n.sum()
        if len(v) <= MAX_BARS:
            return _bars(v, p)
        # Des valeurs presque toutes uniques trahissent une part continue : toute
        # valeur répétée y est alors une masse ponctuelle.
        return _histogram(v, p, atom=1e-4 if p[n == 1].sum() > 0.05 else 0.01)


class ComplexLaw(Law):
    """Loi dans le plan complexe : pas d'ordre, donc ni répartition ni quantiles."""

    def _no_order(self, *_):
        raise ValueError("Les nombres complexes ne sont pas ordonnés : prends d'abord le module, "
                         "la partie réelle ou la phase.")

    cdf = sf_ge = quantile = _no_order

    def summary(self):
        z = self.points(600)
        return {"exact": self.exact, "complex": True, "std": _num(self.std),
                "mean": [_num(self.mean.real), _num(self.mean.imag)],
                "plot": {"kind": "points", "x": z.real.tolist(), "y": z.imag.tolist()}}


class ComplexNormal(ComplexLaw):
    """Gaussienne complexe circulaire CN(mu, var), avec var = E|z - mu|²."""

    normal = gamma = None

    def __init__(self, mu, var):
        self.mean, self.var = complex(mu), float(var)

    @property
    def std(self):
        return float(np.sqrt(self.var))

    def draw(self, rng, n):
        return self.mean + np.sqrt(self.var / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))

    def points(self, n):
        return self.draw(np.random.default_rng(0), n)


class ComplexSamples(ComplexLaw):
    exact = False

    def __init__(self, samples):
        self.samples = samples

    @property
    def mean(self):
        return complex(self.samples.mean())

    @property
    def std(self):
        return float(self.samples.std())

    def points(self, n):
        return self.samples[:n]

    def summary(self):
        return super().summary() | {"n": len(self.samples),
                                    "stderr": _num(self.std / np.sqrt(len(self.samples)))}
