"""Représentations d'une loi : discrète, continue (par sa répartition), ou simulée."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, gammainc, gammaincc, gammaincinv, ndtri
from scipy.stats import ncx2

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
MAX_BARS = 400            # au-delà, un histogramme
BINS = 120


def _num(x):
    x = float(x)
    return x if np.isfinite(x) else None


class Law:
    exact = True

    def sf(self, x):
        """P(X > x)."""
        return 1 - self.cdf(x)

    def _signed(self):
        """Des valeurs des deux côtés de 0 : une moyenne à 1e-17 près y est un zéro. Une petite probabilité, non."""
        low = self.lo if isinstance(self, Continuous) else self.values[0] if isinstance(self, Discrete) else self.samples[0] if isinstance(self, Samples) else 0
        return low < 0

    def summary(self):
        q = self.quantile(np.array(QUANTILES))
        if np.isfinite(self.std):       # un zéro calculé à 1e-17 près s'affiche 0
            q = np.where(np.abs(q) < 1e-12 * self.std, 0.0, q)
        return {
            "exact": self.exact,
            "mean": _num(0.0 if self._signed() and abs(self.mean) < 1e-12 * self.std else self.mean),
            "std": _num(self.std),
            "quantiles": [[p, _num(v)] for p, v in zip(QUANTILES, q)],
            "plot": self.plot(),
        }


def _bars(values, probs):
    return {"kind": "bars", "x": values.tolist(), "y": probs.tolist(),
            "cdf": np.minimum(np.cumsum(probs), 1).tolist()}


def _readable(lo, q1, q3, hi):
    """Bornes du dessin. Une queue immense écraserait le pic : on s'arrête à dix fois l'écart entre quartiles."""
    room = 10 * (q3 - q1)
    if room <= 0 or hi - lo <= 4 * room:
        return lo, hi, False
    return max(lo, q1 - room), min(hi, q3 + room), True


def _histogram(values, weights, atom=0.01):
    """Densité par intervalle, sur la partie centrale (99,9 %) de la loi."""
    c = np.cumsum(weights)
    lo = values[np.searchsorted(c, 0.0005)]
    hi = values[min(np.searchsorted(c, 0.9995), len(values) - 1)]
    lo, hi, cut = _readable(lo, *(values[np.searchsorted(c, q)] for q in (.25, .75)), hi)
    # Une masse ponctuelle (ex. max(X, 0)) écraserait l'histogramme : on la sort.
    heavy = weights > atom
    atoms = [[float(v), float(w)] for v, w in zip(values[heavy], weights[heavy])]
    h, edges = np.histogram(values[~heavy], bins=BINS, range=(lo, hi), weights=weights[~heavy])
    width = edges[1] - edges[0]
    cdf = c[np.clip(np.searchsorted(values, edges[1:], side="right") - 1, 0, len(c) - 1)]
    return {"kind": "histogram", "x": ((edges[1:] + edges[:-1]) / 2).tolist(), "width": width,
            "y": (h / width).tolist(), "cdf": np.minimum(cdf, 1).tolist(), "atoms": atoms,
            **({"cut": float(weights[(values < lo) | (values > hi)].sum())} if cut else {})}


class Tiny(float):
    """Probabilité trop petite pour un nombre ordinaire (sous 10^-300) : elle vaut 0, mais garde son logarithme."""
    def __new__(cls, log10):
        out = super().__new__(cls, 0.0)
        out.log10 = float(log10)
        return out


def chance(ln):
    """e^ln, en nombre ordinaire si possible."""
    return float(np.exp(ln)) if ln > -690 else Tiny(ln / np.log(10))


class Discrete(Law):
    family = None      # (nom, paramètres) si la loi est classique, pour l'affichage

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
        p = np.minimum(c[np.searchsorted(self.values, x, side="right")], 1.0)
        return p if self.whole is None else np.where(p > 1e-12, p, self.whole.cdf(np.floor(x)))

    whole = None          # la loi scipy entière, quand la liste de valeurs s'arrête avant la fin

    def _above(self, x, side):
        c = np.append(np.cumsum(self.probs[::-1])[::-1], 0.0)          # par la fin : une petite chance garde ses chiffres
        p = np.minimum(c[np.searchsorted(self.values, x, side=side)], 1.0)
        if self.whole is None:
            return p
        return np.where(p > 1e-12, p, self.whole.sf(np.floor(x) if side == "right" else np.ceil(x) - 1))

    def sf(self, x):
        return self._above(x, "right")

    def sf_ge(self, x):
        return float(self._above(x, "left"))

    def quantile(self, p):
        i = np.searchsorted(np.cumsum(self.probs), np.asarray(p) - 1e-12)
        return self.values[np.minimum(i, len(self.values) - 1)]

    def plot(self):
        if len(self.values) <= MAX_BARS:
            return _bars(self.values, self.probs)
        keep = (np.cumsum(self.probs) > 1e-6) & (np.cumsum(self.probs[::-1])[::-1] > 1e-6)
        if keep.sum() <= MAX_BARS:
            return _bars(self.values[keep], self.probs[keep])
        # Une masse n'est « à part » que si elle dépasse nettement les autres : sinon le sommet d'une loi étroite disparaîtrait.
        w = np.sort(self.probs)
        usual = w[np.searchsorted(np.cumsum(w), 0.1)]
        return _histogram(self.values, self.probs, atom=max(0.01, 10 * usual))


def _invert(F, p, lo, hi):
    """Le plus petit x tel que F(x) ≥ p : une sécante entre deux dichotomies, quatre fois moins d'appels à F."""
    a, b = np.full(p.shape, lo), np.full(p.shape, hi)
    ya, yb = np.full(p.shape, -1.0), np.full(p.shape, 1.0)
    for step in range(140):
        width, mid = b - a, (a + b) / 2
        if (width <= 2e-15 * np.maximum(np.abs(a), np.abs(b)) + 1e-300).all():
            break
        x = mid
        if step > 5 and step % 3:
            with np.errstate(all="ignore"):
                s = b - yb * width / (yb - ya)
                # Un peu au-delà de la racine estimée, vers le milieu : l'encadrement se referme des deux côtés.
                push = np.maximum(1e-3 * width, 1e-15 * np.abs(s)) if step % 3 == 1 else np.maximum(1e-6 * width, 1e-15 * np.abs(s))
                s = s + np.sign(mid - s) * push
            x = np.where((s > a) & (s < b), s, mid)
        y = F(x) - p
        below = y < 0
        a, ya, b, yb = np.where(below, x, a), np.where(below, y, ya), np.where(below, b, x), np.where(below, yb, y)
    return (a + b) / 2


class Continuous(Law):
    """Loi continue définie par sa fonction de répartition F (vectorisée).

    `cost` compte les évaluations élémentaires cachées dans F, pour ne pas
    empiler des mélanges de mélanges à l'infini.
    """

    def __init__(self, F, lo, hi, *, mean=None, std=None, normal=None, gamma=None, family=None, cost=1, S=None):
        """S : P(X > x) calculée directement, quand on l'a. 1 − F perd tout en dessous de 10⁻¹⁶."""
        self.S = S
        self.F, self.lo, self.hi, self.cost = F, float(lo), float(hi), cost
        self._mean, self._std = mean, std
        self.normal, self.gamma = normal, gamma   # (mu, sigma) ; (forme, échelle)
        self.family = family      # (nom, paramètres) des autres lois classiques
        self._grid = None
        self.terms = self.factors = self.rule = None      # voir rules.py
        self.rough = False       # lue sur une table : voir pivot.py

    @classmethod
    def make_normal(cls, mu, sigma):
        from scipy.special import ndtr
        return cls(lambda x: ndtr((np.asarray(x, float) - mu) / sigma), -np.inf, np.inf,
                   mean=mu, std=sigma, normal=(mu, sigma), S=lambda x: ndtr((mu - np.asarray(x, float)) / sigma))

    @classmethod
    def make_gamma(cls, shape, scale):
        return cls(lambda x: gammainc(shape, np.maximum(x, 0) / scale), 0, np.inf,
                   mean=shape * scale, std=np.sqrt(shape) * scale, gamma=(shape, scale),
                   S=lambda x: gammaincc(shape, np.maximum(x, 0) / scale))

    @classmethod
    def from_quantile(cls, Q, lo=None, hi=None, **more):
        """Loi connue par ses quantiles ; la répartition est relue sur une table très serrée."""
        t = np.linspace(-34, 34, 6001)
        x = np.maximum.accumulate(np.asarray(Q(expit(t)), float))

        def F(v):
            return expit(np.interp(v, x, t, left=-np.inf, right=np.inf))
        return cls(F, x[0] if lo is None else lo, x[-1] if hi is None else hi, **more)

    @classmethod
    def from_scipy(cls, d, family=None):
        lo, hi = d.support()
        if family is None and d.dist.name == "uniform":
            family = "uniform", (float(lo), float(hi))
        if family is None and d.dist.name == "beta" and len(d.args) == 2 and not d.kwds:
            family = "beta", d.args
        return cls(d.cdf, lo, hi, mean=float(d.mean()), std=float(d.std()), family=family, S=d.sf)

    def cdf(self, x):
        return np.clip(self.F(np.asarray(x, float)), 0, 1)

    def sf(self, x):
        return np.clip(self.S(np.asarray(x, float)), 0, 1) if self.S else 1 - self.cdf(x)

    def sf_ge(self, x):
        return float(self.sf(x))

    def quantile(self, p):
        p = np.asarray(p, float)
        if self.normal and self.normal[1] > 0:
            return self.normal[0] + self.normal[1] * ndtri(p)
        if self.gamma:
            return self.gamma[1] * gammaincinv(self.gamma[0], p)
        lo, hi = self._bracket()
        return _invert(self.cdf, p, lo, hi)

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
        lo, q1, q3, hi = self.quantile(np.array([0.001, 0.25, 0.75, 0.999]))
        lo, hi, cut = _readable(lo, q1, q3, hi)
        e = np.linspace(lo, hi, 201)
        F = self.cdf(e)
        return {"kind": "density", "x": ((e[1:] + e[:-1]) / 2).tolist(), "width": e[1] - e[0],
                "y": (np.diff(F) / (e[1] - e[0])).tolist(),
                "cdf": ((F[1:] + F[:-1]) / 2).tolist(), "atoms": [], **({"cut": float(1 - F[-1] + F[0])} if cut else {})}


def _std_error(x, parts):
    """Erreur type de l'écart-type, mesurée comme pour la moyenne."""
    if parts and len(x) >= 50 * parts:
        size = len(x) // parts
        return float(x[:size * parts].reshape(parts, size).std(1).std(ddof=1) / np.sqrt(parts))
    s = x.std()
    return float(np.sqrt(max(((x - x.mean()) ** 4).mean() - s ** 4, 0) / len(x)) / (2 * s)) if s > 0 else 0.0


def _spread_error(x, parts):
    """Erreur type de la moyenne. Avec des séries, elle se mesure : c'est leur dispersion."""
    if not parts or len(x) < 50 * parts:
        return float(x.std() / np.sqrt(len(x)))
    size = len(x) // parts
    return float(x[:size * parts].reshape(parts, size).mean(1).std(ddof=1) / np.sqrt(parts))


class Samples(Law):
    exact = False

    def __init__(self, samples, parts=None):
        """`parts` : les tirages sont faits de tant de séries indépendantes, bien réparties chacune (voir Sampler)."""
        samples = np.asarray(samples, float)
        self.error = _spread_error(samples, parts)
        self.std_error = _std_error(samples, parts)
        self.samples = np.sort(samples)
        self.even = parts is not None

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

    def _quantile_error(self, p):
        """Demi-écart entre les quantiles voisins, à une erreur type de part et d'autre de p."""
        e = np.sqrt(p * (1 - p) / len(self.samples))
        return float(np.diff(self.quantile(np.clip([p - e, p + e], 0, 1)))[0] / 2)

    def summary(self):
        # Quand un seul tirage pèse plus de 5 % de la variance, la moyenne dépend de la chance.
        gaps = (self.samples - self.mean) ** 2
        heavy = bool(np.isfinite(total := gaps.sum()) and total > 0 and gaps.max() > .05 * total)
        return super().summary() | {"n": len(self.samples), "stderr": _num(self.error), "even": self.even, "std_error": _num(self.std_error),
                                    "quantile_errors": [_num(self._quantile_error(p)) for p in QUANTILES], **({"unstable": True} if heavy else {})}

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
    is_complex = True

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


class VectorLaw(Law):
    """Loi d'un vecteur ; `mean`, `std` et `corr` sont des tableaux par composante."""

    def _scalar_only(self, *_):
        raise ValueError("C'est un vecteur : extrais un élément, x[i], ou résume-le, x.reduce(...).")

    cdf = sf_ge = quantile = _scalar_only

    def element(self, i):
        """La loi d'un seul élément, sans refaire de calcul."""
        raise NotImplementedError

    def elements(self, most=12, same=False):
        """La loi de chaque élément, pour le Scope : les éléments de même loi ensemble, au plus `most` lois."""
        mean, std = np.asarray(self.mean), np.asarray(self.std)
        groups = {}
        for i in range(len(mean)):
            groups.setdefault(() if same else self._alike(i, mean, std), []).append(i)
        groups = list(groups.values())
        if len(groups) > most:
            groups = [groups[round(k * (len(groups) - 1) / (most - 1))] for k in range(most)]
        out = []
        for g in groups:
            s = self.element(g[0]).summary()
            out.append({"of": [i + 1 for i in g], "mean": s["mean"], "std": s["std"], "plot": s["plot"],
                        "median": None if self.is_complex else s["quantiles"][2][1]})
        return out

    def _alike(self, i, mean, std):
        return complex(mean[i]), float(std[i])

    def summary(self):
        lo, mid, hi = self.bands()
        mean = np.asarray(self.mean)
        return {"exact": self.exact, "vector": True, "dim": len(mean), "complex": self.is_complex,
                "mean": {"re": mean.real.tolist(), "im": mean.imag.tolist()},
                "std": self.std.tolist(), "corr": self.corr(),
                "plot": {"kind": "bands", "lo": lo.tolist(), "mid": mid.tolist(), "hi": hi.tolist()}}


def _corr(cov, is_complex):
    d = np.sqrt(np.maximum(np.diag(cov).real, 0))
    d = np.where(d > 0, d, np.inf)
    c = cov / np.outer(d, d)
    return np.round(np.abs(c) if is_complex else c.real, 3).tolist()


class VectorNormal(VectorLaw):
    """Vecteur gaussien réel, ou complexe circulaire avec cov = E[(z-μ)(z-μ)ᴴ]."""

    def __init__(self, mean, cov, is_complex, root=None):
        self.mean, self.cov, self.is_complex, self.root = mean, cov, is_complex, root

    @property
    def dim(self):
        return len(self.mean)

    @property
    def std(self):
        return np.sqrt(np.maximum(np.diag(self.cov).real, 0))

    def corr(self):
        return _corr(self.cov, self.is_complex)

    def element(self, i):
        mu, var = self.mean[i], max(float(self.cov[i, i].real), 0.0)
        if self.is_complex:
            return ComplexNormal(complex(mu), var)
        return Continuous.make_normal(float(mu), var ** .5) if var else Discrete.point(float(mu))

    def bands(self):
        """Quantiles 5, 50 et 95 % de chaque composante (de son module si complexe)."""
        s = self.std
        if not self.is_complex:
            return self.mean + np.outer([-1.6448536269514729, 0, 1.6448536269514729], s)
        q = np.array([0.05, 0.5, 0.95])[:, None]
        m = np.abs(self.mean)
        if not m.any():
            return s * np.sqrt(-np.log1p(-q))
        s = np.maximum(s, 1e-12 * max(s.max(), m.max())) / np.sqrt(2)
        with np.errstate(all="ignore"):
            out = np.sqrt(ncx2.ppf(q, 2, (m / s) ** 2)) * s
        return np.where(np.isfinite(out), out, m)

    def draw(self, rng, n):
        g = rng.normal(size=(n, self.root.shape[1]))
        if self.is_complex:
            g = (g + 1j * rng.normal(size=g.shape)) / np.sqrt(2)
        return self.mean + g @ self.root.T


class VectorSamples(VectorLaw):
    exact = False
    ROWS = 50_000      # suffisant pour les quantiles et corrélations affichés

    def __init__(self, samples):
        self.samples = samples
        self.is_complex = np.iscomplexobj(samples)

    @property
    def mean(self):
        return self.samples.mean(0)

    @property
    def std(self):
        return self.samples.std(0)

    def element(self, i):
        x = self.samples[:, i]
        return ComplexSamples(x) if self.is_complex else Samples(x)

    def _alike(self, i, mean, std):
        return i            # simulés : jamais tout à fait pareils

    def corr(self):
        x = self.samples[:self.ROWS]
        x = x - x.mean(0)
        return _corr(x.T @ x.conj() / len(x), self.is_complex)

    def bands(self):
        x = self.samples[:self.ROWS]
        return np.quantile(np.abs(x) if self.is_complex else x, [0.05, 0.5, 0.95], axis=0)

    def summary(self):
        return super().summary() | {"n": len(self.samples), "rows": min(len(self.samples), self.ROWS)}


class Circle(ComplexLaw):
    """Module constant : radius·exp(iθ), θ uniforme, ou parmi `phases` angles 2πk/phases."""

    normal = gamma = None
    is_complex = True
    mean = 0j

    def __init__(self, radius, phases=None):
        self.radius, self.phases = float(radius), phases

    @property
    def std(self):
        return self.radius

    @property
    def values(self):
        """Les points possibles, quand il y en a un nombre fini."""
        z = self.radius * np.exp(2j * np.pi * np.arange(self.phases) / self.phases)
        return np.round(z.real, 12) + 0.0 + 1j * (np.round(z.imag, 12) + 0.0)

    def draw(self, rng, n):
        if self.phases:
            return self.values[rng.integers(self.phases, size=n)]
        return self.radius * np.exp(1j * rng.uniform(-np.pi, np.pi, n))

    def points(self, n):
        return self.draw(np.random.default_rng(0), n)


class NoisyCircle(ComplexLaw):
    """Module constant plus bruit gaussien complexe centré de variance `var`."""

    normal = gamma = None
    is_complex = True
    mean = 0j

    def __init__(self, circle, var):
        self.circle, self.var = circle, float(var)

    @property
    def std(self):
        return float(np.sqrt(self.circle.radius ** 2 + self.var))

    def draw(self, rng, n):
        return self.circle.draw(rng, n) + ComplexNormal(0, self.var).draw(rng, n)

    def points(self, n):
        return self.draw(np.random.default_rng(0), n)


class IidVector(VectorLaw):
    """Composantes indépendantes, toutes de loi `component`."""

    def __init__(self, component, dim):
        self.component, self.dim = component, dim
        self.is_complex = getattr(component, "is_complex", False)
        self.mean, self.std = np.full(dim, component.mean), np.full(dim, component.std)

    def element(self, i):
        return self.component

    def _alike(self, i, mean, std):
        return ()

    def corr(self):
        return np.eye(self.dim).tolist()

    def bands(self):
        c = self.component
        if isinstance(c, Circle):
            q = [c.radius] * 3
        elif isinstance(c, NoisyCircle):        # module d'une gaussienne décentrée
            q = VectorNormal(np.array([c.circle.radius + 0j]), np.array([[c.var]]), True).bands()[:, 0]
        elif isinstance(c, ComplexNormal):
            q = VectorNormal(np.array([c.mean]), np.array([[c.var]]), True).bands()[:, 0]
        else:
            q = c.quantile(np.array([0.05, 0.5, 0.95]))
        return np.repeat(np.asarray(q, float)[:, None], self.dim, axis=1)


class MixedVector(VectorLaw):
    """Morceaux indépendants mis bout à bout : chacun est une loi simple, ou celle d'un vecteur."""

    def __init__(self, parts, is_complex=False):
        self.parts, self.is_complex = [p if isinstance(p, VectorLaw) else IidVector(p, 1) for p in parts], is_complex
        self.where = [(p, i) for p in self.parts for i in range(len(p.mean))]
        self.mean, self.std = (np.concatenate([np.asarray(getattr(p, k)) for p in self.parts]) for k in ("mean", "std"))

    @property
    def dim(self):
        return len(self.where)

    def element(self, i):
        part, k = self.where[i]
        return part.element(k)

    def _alike(self, i, mean, std):
        part, k = self.where[i]
        return id(part), part._alike(k, np.asarray(part.mean), np.asarray(part.std))

    def corr(self):
        out, at = np.eye(self.dim), 0
        for p in self.parts:
            n = len(p.mean)
            out[at:at + n, at:at + n] = p.corr()
            at += n
        return out.tolist()

    def bands(self):
        return np.concatenate([p.bands() for p in self.parts], axis=1)
