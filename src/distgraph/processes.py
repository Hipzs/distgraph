"""Blocs qui fabriquent leurs tirages d'une façon à eux : évolution dans le temps, file d'attente, lien, apprentissage.

Un `Made` décrit comment tirer, et, quand elle existe, la loi exacte. Le moteur le traite comme un nouveau tirage :
le résultat ne dépend plus des blocs branchés avant lui.
`law(i)` est la loi de l'entrée i (NotExact si elle est simulée), `take(i, m)` en donne m tirages neufs.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import stats
from scipy.signal import lfilter
from scipy.special import expit, logit, ndtr, stdtr, xlogy

from .engine import MAX_SUPPORT, RV, NotExact, _affine, _repeat, as_rv
from .laws import Continuous, Discrete, VectorNormal
from .metrics import chart, curve, line, pct, span


class Made:
    dim = None
    cost = 1
    nature = "continuous"

    def law(self, law):
        raise NotExact

    def component(self, i, law):
        raise NotExact

    def lines(self, law):
        return []

    def report(self, laws, out):
        return []


# --- le temps --------------------------------------------------------------------------
class Path(Made):
    """Y₁ … Yₙ : chaque pas garde une part `keep` de la valeur d'avant, et ajoute un nouveau tirage de X."""

    def __init__(self, n, keep, start):
        self.dim = self.cost = n
        self.keep, self.start = keep, start

    def law(self, law):
        x = law(0)
        if not getattr(x, "normal", None):
            raise NotExact
        k = np.arange(self.dim)
        M = np.tril(self.keep ** np.maximum(k[:, None] - k, 0).astype(float))
        return VectorNormal(M @ np.full(self.dim, x.normal[0]) + self.start * self.keep ** (k + 1.0), x.normal[1] ** 2 * M @ M.T, False)

    def component(self, i, law):
        if self.keep != 1:
            raise NotExact
        out = _repeat(law(0), i + 1, "sum", 1)
        return Discrete(out.values + self.start, out.probs) if isinstance(out, Discrete) else _affine(out, 1, self.start)

    def draw(self, take, law, n, rng):
        x = np.array(take(0, n * self.dim).reshape(n, self.dim), float)
        x[:, 0] += self.keep * self.start
        return np.cumsum(x, axis=1) if self.keep == 1 else lfilter([1], [1, -self.keep], x, axis=1)

    def lines(self, law):
        return [rf"Y_t = {'' if self.keep == 1 else f'{self.keep:g}'.replace('.', '{,}') + ' '}Y_{{t-1}} + X_t"]


def random_path(x, n=20, keep=1, start=0):
    """Vecteur des n valeurs d'une quantité suivie pas à pas : y = keep·y + nouveau tirage de x. keep=1 : marche au hasard."""
    if not 1 <= n <= 256:
        raise ValueError("Nombre de pas : entre 1 et 256.")
    if not -1 <= keep <= 1:
        raise ValueError("La part gardée doit être entre -1 et 1 : au-delà, la quantité explose.")
    return RV("made", (x,), spec=Path(int(n), float(keep), float(start)))


class Chain(Made):
    """Des états qui s'enchaînent : la suite ne dépend que de l'état présent."""
    nature = "discrete"

    def __init__(self, table, values, start, n, names=None, plain=False):
        self.names, self.plain = names, plain          # `plain` : les valeurs ne sont que des numéros
        self.dim = self.cost = n
        self.P, self.values, self.start = table, values, start
        self.at = [np.eye(len(values))[start] @ np.linalg.matrix_power(table, k + 1) for k in range(n)]

    def component(self, i, law):
        return Discrete(self.values, np.maximum(self.at[i], 0))

    def draw(self, take, law, n, rng):
        out, s, F = np.empty((n, self.dim)), np.full(n, self.start), np.cumsum(self.P, axis=1)
        F[:, -1] = 1
        for t in range(self.dim):
            s = (rng.random(n)[:, None] > F[s]).sum(1)
            out[:, t] = self.values[s]
        return out

    def stationary(self):
        """Part du temps passée dans chaque état à la longue, en partant de l'état de départ."""
        far = (self.P + np.eye(len(self.P))) / 2          # mêmes parts du temps, sans va-et-vient
        for _ in range(60):
            far = far @ far
            far /= far.sum(1, keepdims=True)
        return far[self.start]

    def report(self, laws, out):
        p, t = self.stationary(), np.arange(self.dim + 1)
        at = np.vstack([np.eye(len(self.P))[self.start], *self.at])
        name = self.names or [f"{v:g}".replace(".", ",") for v in self.values]
        word = "" if self.names else "état "
        top = int(np.argmax(self.at[-1]))
        stats = [[f"{word}{name[j]}, au pas {self.dim}".capitalize() if word else f"{name[j]}, au pas {self.dim}", pct(self.at[-1][j])] for j in sorted(range(len(p)), key=lambda j: (j != top, j))[:3]]
        if not self.plain:
            stats = [["Valeur à la fin", float(self.at[-1] @ self.values)], ["À la longue", float(p @ self.values)]]
        return [{"stats": stats},
                {"title": "Chance d'être dans chaque état"}, chart([line(t, at[:, j], f"{word}{name[j]}") for j in range(min(len(p), 8))], "pas", unit="%"),
                {"table": {"head": ["État", f"Au pas {self.dim}", "À la longue"], "rows": [[name[j], pct(self.at[-1][j]), pct(p[j])] for j in range(len(p))]}},
                {"text": "« À la longue » : la part du temps passée dans chaque état, en partant de " + ("« " + name[self.start] + " »" if self.names else "l'état " + name[self.start]) + "."},
                *([{"text": "Dans le fil qui sort, chaque état porte un numéro : " + ", ".join(f"{j + 1} pour « {v} »" for j, v in enumerate(name)) + "."}] if self.names else [])]


def state_chain(table, values=None, start=1, n=20, names=None):
    """Vecteur des n états suivants d'une chaîne de Markov. `table` : une ligne par état, la chance d'aller vers chacun."""
    if len({len(row) for row in table}) > 1:
        raise ValueError("Toutes les lignes doivent avoir autant de nombres : un par état.")
    P = np.array(table, float)
    if P.ndim != 2 or P.shape[0] != P.shape[1] or not 2 <= len(P) <= 30:
        raise ValueError("Il faut autant de colonnes que de lignes, entre 2 et 30 : une par état.")
    if (P < 0).any() or np.abs(P.sum(1) - 1).max() > 1e-6:
        raise ValueError("Chaque ligne doit contenir des probabilités dont la somme fait 1.")
    v = np.arange(1, len(P) + 1.0) if values is None else np.array(values, float)
    if len(v) != len(P):
        raise ValueError(f"Il faut une valeur par état : {len(P)} attendues, {len(v)} reçues.")
    if names is not None and (len(names) != len(P) or len(set(names)) < len(names)):
        raise ValueError(f"Il faut un nom différent par état : {len(P)} attendus, {len(names)} reçus.")
    if not 1 <= start <= len(P):
        raise ValueError(f"État de départ : un numéro de 1 à {len(P)}.")
    if not 1 <= n <= 256:
        raise ValueError("Nombre de pas : entre 1 et 256.")
    return RV("made", (), spec=Chain(P / P.sum(1, keepdims=True), v, int(start) - 1, int(n), names and list(names), values is None))


# --- file d'attente --------------------------------------------------------------------
class Queue(Made):
    nature = "mixed"
    cost = 12

    def __init__(self, servers, what):
        self.servers, self.what = servers, what
        self.nature = "mixed" if what == "wait" else "continuous"

    def load(self, gap, service):
        rho = service / (self.servers * gap) if gap > 0 else np.inf
        if not rho < 1:
            much = f"il arrive {_n(rho)} fois ce que les serveurs peuvent traiter" if np.isfinite(rho) else "les arrivées ne sont séparées par aucun temps"
            raise ValueError(f"La file grandit sans fin : {much}. Ajoute un serveur, ou raccourcis le service.")
        if rho > .9995:
            raise ValueError("Les serveurs sont occupés plus de 99,95 % du temps : l'attente est immense, et trop lente à simuler. Ajoute un serveur, ou raccourcis le service.")
        return rho

    def draw(self, take, law, n, rng):
        known = [(l.mean, l.std) if (l := law(i)) is not None else (float((x := take(i, 20_000)).mean()), float(x.std())) for i in (0, 1)]
        means = [m for m, _ in known]
        rho = self.load(*means)
        lanes = 400 if n < 20_000 else 2000 if rho < .85 else 20_000          # près de la saturation, une file oublie très lentement : il en faut beaucoup
        keep = -(-n // lanes)
        W, out = np.zeros((lanes, self.servers)), np.empty((lanes, keep))
        warm = int(min(4000, 60 / (1 - rho) ** 2 + 60))
        if rho >= .85 and all(np.isfinite(s) for _, s in known):
            # Départ déjà proche du régime établi (approximation d'Allen-Cunneen, juste quand la file sature).
            load, spread = means[1] / means[0], sum((s / m) ** 2 for m, s in known) / 2
            busy = rng.random(lanes) < erlang(self.servers, load)
            W[:, 0] = busy * rng.exponential(means[1] / (self.servers - load) * max(spread, 1e-9), lanes)
            W[:, 1:] = W[:, :1] + rng.exponential(means[1], (lanes, self.servers - 1))
            W.sort(axis=1)
            warm = 400
        block, left = 0, 0
        for t in range(warm + keep):
            if not left:
                left = min(500, warm + keep - t)
                gaps, work, block = take(0, left * lanes).reshape(left, lanes), take(1, left * lanes).reshape(left, lanes), 0
                if (gaps < 0).any() or (work < 0).any():
                    raise ValueError("Le temps entre deux arrivées et la durée du service doivent être positifs.")
            wait = W[:, 0].copy()
            if t >= warm:
                out[:, t - warm] = wait + (work[block] if self.what == "stay" else 0)
            W[:, 0] += work[block]
            W = np.maximum(W - gaps[block][:, None], 0)
            if self.servers > 1:
                W.sort(axis=1)
            block, left = block + 1, left - 1
        return out.ravel()[:n]

    def report(self, laws, out):
        gap, service = (l.mean for l in laws)
        rho = self.load(gap, service)
        rows = [["Occupation des serveurs", pct(rho)], ["Personnes en attente, en moyenne", (out.mean - (service if self.what == "stay" else 0)) / gap]]
        parts = [{"stats": [["Occupation", pct(rho)], ["En moyenne", out.mean], ["9 fois sur 10, moins de", float(out.quantile(np.array(.9)))]]}]
        if all(getattr(l, "gamma", None) and l.gamma[0] == 1 for l in laws):
            wait = erlang(self.servers, service / gap)
            rows += [["Chance d'attendre (formule d'Erlang)", pct(wait)], ["Attente moyenne (formule)", wait * service / (self.servers - service / gap)]]
        if not np.isfinite(laws[1].std):
            parts.append({"text": "Attention : la durée du service a un écart-type infini : l'attente moyenne l'est aussi, et le chiffre simulé ne veut rien dire. Lis plutôt les quantiles."})
        few = range(max(1, int(np.ceil(service / gap + 1e-9))), max(1, int(np.ceil(service / gap))) + 5)
        more = [[f"{c}", pct(service / gap / c), erlang(c, service / gap) * service / (c - service / gap)] for c in few if service / gap / c < .9995]
        return parts + [{"table": {"head": ["", ""], "rows": rows}}, {"title": "Et avec un autre nombre de serveurs ?"},
                        {"table": {"head": ["Serveurs", "Occupation", "Attente moyenne"], "rows": more}},
                        {"text": "Cette table suppose des arrivées et des services sans mémoire (lois exponentielles) : un ordre de grandeur pour les autres lois."}]


def erlang(c, a):
    """Chance d'attendre avec c serveurs et une charge a (formule C d'Erlang)."""
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b / (1 - a / c * (1 - b))


def queue_time(gap, service, servers=1, what="wait"):
    """Temps d'attente (ou de séjour, what="stay") dans une file : `gap` entre deux arrivées, `service` pour servir une personne."""
    if what not in ("wait", "stay"):
        raise ValueError('File : choisis "wait" ou "stay".')
    if not 1 <= servers <= 50:
        raise ValueError("Nombre de serveurs : entre 1 et 50.")
    return RV("made", (gap, service), spec=Queue(int(servers), what))


# --- lier des entrées ------------------------------------------------------------------
class Linked(Made):
    """Mêmes lois qu'avant, mais tirées ensemble : `kind` dit comment, `rho` à quel point."""

    def __init__(self, k, kind, rho):
        self.dim, self.kind, self.rho, self.cost = k, kind, rho, 2

    def law(self, law):
        laws = [law(i) for i in range(self.dim)]
        if self.kind != "normal" or not all(getattr(l, "normal", None) for l in laws):
            raise NotExact
        s = np.array([l.normal[1] for l in laws])
        return VectorNormal(np.array([l.normal[0] for l in laws]), np.outer(s, s) * self._corr(), False)

    def component(self, i, law):
        return law(i)

    def _corr(self):
        return np.full((self.dim, self.dim), self.rho) + (1 - self.rho) * np.eye(self.dim)

    def ranks(self, n, rng):
        """n lignes de rangs entre 0 et 1, uniformes un par un, liés entre eux."""
        k, rho = self.dim, self.rho
        if self.kind in ("normal", "t"):
            z = rng.standard_normal((n, k)) @ np.linalg.cholesky(self._corr() + 1e-12 * np.eye(k)).T
            return ndtr(z) if self.kind == "normal" else stdtr(4, z / np.sqrt(rng.chisquare(4, n) / 4)[:, None])
        if rho < 1e-6:
            return rng.random((n, k))
        tau = 2 / np.pi * np.arcsin(rho)            # même lien de rang (tau de Kendall) qu'une gaussienne de corrélation rho
        e = rng.exponential(size=(n, k))
        if self.kind == "low":                      # Clayton
            a = 2 * tau / (1 - tau)
            return (1 + e / rng.gamma(1 / a, size=n)[:, None]) ** (-1 / a)
        a = 1 - tau                                 # Gumbel : loi stable positive (Chambers, Mallows et Stuck)
        u, w = np.pi * rng.random(n), rng.exponential(size=n)
        s = np.sin(a * u) / np.sin(u) ** (1 / a) * (np.sin((1 - a) * u) / w) ** ((1 - a) / a)
        return np.exp(-(e / s[:, None]) ** a)

    def draw(self, take, law, n, rng):
        u, out = np.clip(self.ranks(n, rng), 1e-300, 1 - 1e-16), np.empty((n, self.dim))
        for i in range(self.dim):
            l = law(i)
            if l is not None and (isinstance(l, Discrete) or getattr(l, "normal", None)):
                out[:, i] = l.quantile(u[:, i])
            else:                                   # mêmes tirages qu'avant, rangés dans l'ordre des rangs liés
                out[np.argsort(u[:, i]), i] = np.sort(take(i, n))
        return out

    def _obtained(self, laws, u):
        """(corrélation des deux premières entrées, estimée ?). None si une loi n'a pas d'écart-type."""
        a, b = laws[:2]
        if self.kind == "normal" and getattr(a, "normal", None) and getattr(b, "normal", None):
            return self.rho, False
        if not all(np.isfinite(l.std) and l.std > 0 for l in (a, b)):
            return None, True
        v = np.clip(u, 1e-9, 1 - 1e-9)
        return float(np.corrcoef(a.quantile(v[:, 0]), b.quantile(v[:, 1]))[0, 1]), True

    def report(self, laws, out):
        u = self.ranks(100_000, np.random.default_rng(0))[:, :2]
        rare = lambda a: float(((u < .05).all(1) if a else (u > .95).all(1)).mean() / .05)
        got, gap = self._obtained(laws, u)
        note = "" if got is not None and abs(got - self.rho) < .02 else (
            f"Tu as réglé {_n(self.rho)} : c'est la corrélation de deux lois normales liées de la même façon. "
            + ("Une de tes lois n'a pas d'écart-type, donc pas de corrélation." if got is None else "Avec tes lois, elle est différente, car le lien porte sur les rangs."))
        return [{"stats": [["Corrélation obtenue", "aucune" if got is None else got if not gap else round(got, 2)], ["Très bas ensemble", pct(rare(True))], ["Très hauts ensemble", pct(rare(False))]]},
                {"text": "« Très bas ensemble » : quand la première est dans ses 5 % les plus basses, chance que la deuxième y soit aussi. Sans lien, ce serait 5 %."},
                *([{"text": note}] if note else []),
                chart([line(u[:800, 0], u[:800, 1], "rangs", points=True)], "rang de la première", ylab="rang de la deuxième"),
                {"text": "Chaque élément du vecteur garde la loi de son entrée. Sors-les avec « Élément i », dans l'ordre des fils."}]


def linked(*xs, rho=0.7, kind="normal"):
    """Vecteur des mêmes lois, tirées ensemble avec la corrélation rho : kind "normal", "t" (extrêmes liés),
    "low" (elles chutent ensemble) ou "high" (elles montent ensemble)."""
    if len(xs) < 2:
        raise ValueError("Branche au moins deux entrées à lier.")
    if kind not in ("normal", "t", "low", "high"):
        raise ValueError('Lien : choisis "normal", "t", "low" ou "high".')
    if not (-1 / (len(xs) - 1) < rho < 1):
        raise ValueError(f"Avec {len(xs)} entrées, la corrélation doit être entre {_n(-1 / (len(xs) - 1))} et 1.")
    if kind in ("low", "high") and rho < 0:
        raise ValueError("Ce lien n'existe que dans le même sens : corrélation positive, ou choisis « classique ».")
    return RV("made", xs, spec=Linked(len(xs), kind, float(rho)))


# --- apprendre des mesures -------------------------------------------------------------
def _measures(text):
    """« 1,2 ; 3 ; 5+ » -> [(valeur, encore en marche ?)]. Le + marque une durée incomplète."""
    out = []
    parts = str(text).replace("\n", ";")
    parts = parts.split(";") if ";" in parts else re.split(r",?\s+", parts.strip()) if re.search(r"\s", parts.strip()) else parts.split(",") if "." in parts or parts.count(",") != 1 else [parts]
    for item in parts:
        item = item.strip().rstrip(",")
        if not item:
            continue
        item = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", item)          # « 1 000 »
        if item.startswith("+"):
            raise ValueError(f"Mesures : « {item} » ? Le + se met après le nombre : {item[1:]}+.")
        try:
            out.append((float(item.rstrip("+").replace(",", ".")), item.endswith("+")))
        except ValueError:
            raise ValueError(f"Mesures : « {item} » n'est pas un nombre.") from None
    if len(out) > 100_000:
        raise ValueError("Au plus 100 000 mesures.")
    return out


class Learned(Made):
    """Loi d'un paramètre après des mesures : l'idée de départ, pondérée par ce que les mesures rendent plausible."""

    def __init__(self, about, data, sigma, give):
        self.about, self.sigma, self.give = about, sigma, give
        x = np.array([v for v, _ in data], float)
        late = np.array([c for _, c in data], bool)
        if late.any() and about != "life":
            raise ValueError("Le « + » (durée incomplète) n'a de sens que pour une durée moyenne.")
        if about == "share" and not np.isin(x, (0, 1)).all():
            raise ValueError("Proportion : écris une suite de 1 (oui) et de 0 (non).")
        if about == "rate" and ((x < 0) | (x != np.round(x))).any():
            raise ValueError("Fréquence : écris des nombres entiers, un par période.")
        if about == "life" and (x <= 0).any():
            raise ValueError("Durée : écris des nombres positifs.")
        self.n, self.sum, self.deaths, self.x = len(x), float(x.sum()), int((~late).sum()), x
        self.nature = "discrete" if give == "next" and about in ("share", "rate") else "continuous"

    def score(self, t):
        """Log-vraisemblance des mesures, si le paramètre vaut t."""
        t = np.asarray(t, float)
        if not self.n:
            return np.zeros(t.shape)
        with np.errstate(all="ignore"):
            if self.about == "mean":
                return -self.n * (t - self.sum / self.n) ** 2 / (2 * self.sigma ** 2)
            if self.about == "share":
                return np.where((t >= 0) & (t <= 1), xlogy(self.sum, t) + xlogy(self.n - self.sum, 1 - t), -np.inf)
            if self.about == "rate":
                return np.where(t >= 0, xlogy(self.sum, t) - self.n * t, -np.inf)
            return np.where(t > 0, -self.deaths * np.log(t) - self.sum / t, -np.inf)

    def law(self, law):
        prior = law(0)
        if self.give == "next":
            raise NotExact
        return self.posterior(prior)

    def posterior(self, prior):
        if not self.n:
            return prior          # rien de neuf : l'idée de départ reste
        if self.about == "mean" and getattr(prior, "normal", None):          # normale et normale : une normale, sans grille
            (m, s), v = prior.normal, self.sigma ** 2 / self.n
            return Continuous.make_normal((m * v + self.sum / self.n * s * s) / (v + s * s), float(np.sqrt(v * s * s / (v + s * s))))
        if isinstance(prior, Discrete):
            w = self._weights(self.score(prior.values), prior.probs)
            return Discrete(prior.values, w)
        if not isinstance(prior, Continuous):
            raise NotExact
        if self.about == "rate" and getattr(prior, "gamma", None):          # gamma et Poisson : une gamma
            k, s = prior.gamma
            return Continuous.make_gamma(k + self.sum, 1 / (1 / s + self.n))
        lo, hi = -34.0, 34.0
        if self.about == "share":          # rien hors de 0 et 1 : la grille s'arrête juste là
            lo, hi = np.clip(logit(np.clip([float(prior.cdf(np.array(0.0))), float(prior.cdf(np.array(1.0)))], 1e-15, 1 - 1e-15)), lo, hi)
        for last in (False, False, True):           # se resserre sur l'endroit où les mesures concentrent la loi
            t = np.linspace(lo, hi, 8001 if last else 1501)
            u = expit(t)
            x = prior.quantile(u)
            if self.about == "share":
                x = np.where(np.abs(x - np.clip(x, 0, 1)) < 1e-9, np.clip(x, 0, 1), x)
            w = self._weights(self.score(x), u * expit(-t))
            near = np.flatnonzero(w > 1e-17 * w.max())
            lo, hi = t[max(near[0] - 1, 0)], t[min(near[-1] + 1, len(t) - 1)]
        if w[-1] > 1e-9 * w.max() and x[-1] < min(prior.hi, 1 - 1e-6 if self.about == "share" else np.inf) or w[0] > 1e-9 * w.max() and x[0] > prior.lo:
            x, w = self._far(prior)
        c = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2)])
        c /= c[-1]
        w[[0, -1]] /= 2          # les deux bouts comptent pour moitié
        keep = np.concatenate([[True], np.diff(x) > 0])
        x, c, w = x[keep], c[keep], w[keep] / w[keep].sum()
        mean = float(w @ x)
        out = Continuous(lambda v: np.interp(v, x, c, left=0, right=1), x[0], x[-1], mean=mean, std=float(np.sqrt(w @ (x - mean) ** 2)))
        out.quantile = lambda p: np.interp(p, c, x)
        return out

    def _far(self, prior):
        """Des mesures loin de l'idée de départ : on cherche entre elles, avec les chances des deux queues."""
        peak = self.sum / (self.deaths if self.about == "life" else self.n)
        middle = float(prior.quantile(np.array(.5)))
        lo, hi = max(prior.lo, min(middle, peak) - .2 * abs(peak - middle)), min(prior.hi, max(middle, peak) + .2 * abs(peak - middle))
        for _ in range(4):
            e = np.linspace(lo, hi, 8002)
            x = (e[1:] + e[:-1]) / 2
            mass = np.where(x < middle, np.diff(prior.cdf(e)), -np.diff(prior.sf(e)))
            seen = self.score(x) + np.log(mass, out=np.full(len(x), -np.inf), where=mass > 0)
            i = int(np.argmax(seen))
            if not np.isfinite(seen[i]) or mass[i] < 1e-290:          # l'idée de départ n'a plus de chiffre juste ici
                raise ValueError("Ces mesures contredisent trop ton idée de départ pour un calcul sûr : pars d'une loi plus large.")
            w = np.exp(seen - seen[i])
            w /= w.sum()
            near = np.flatnonzero(w > 1e-15 * w.max())
            if near[-1] - near[0] > 2000:
                break
            lo, hi = e[max(near[0] - 1, 0)], e[min(near[-1] + 2, len(e) - 1)]
        if not prior.S and mass[int(w.argmax())] < 1e-11:
            raise ValueError("Ces mesures contredisent trop ton idée de départ pour un calcul sûr : pars d'une loi plus large.")
        return x, w

    def _weights(self, score, base):
        best = np.max(score[base > 0], initial=-np.inf)
        if not np.isfinite(best):
            raise ValueError("Ces mesures sont impossibles avec cette idée de départ : élargis-la.")
        w = base * np.exp(np.minimum(score - best, 0))
        return w / w.sum()

    def draw(self, take, law, n, rng):
        prior = law(0)
        if prior is not None and (isinstance(prior, Discrete) or isinstance(prior, Continuous)):
            theta = np.asarray(self.posterior(prior).quantile(rng.random(n)), float)
        else:
            t = take(0, max(n, 200_000))
            w = self._weights(self.score(t), np.full(len(t), 1 / len(t)))
            if 1 / (w @ w) < 200:
                raise ValueError("Les mesures contredisent trop l'idée de départ pour une simulation : pars d'une loi plus large.")
            theta = rng.choice(t, n, p=w)
        if self.give != "next":
            return theta
        if self.about == "mean":
            return rng.normal(theta, self.sigma)
        if self.about == "share":
            return (rng.random(n) < theta).astype(float)
        return rng.poisson(theta).astype(float) if self.about == "rate" else rng.exponential(theta)

    def lines(self, law):
        f = {"mean": r"\mathcal{N}(\theta,\, \sigma^2)", "share": r"\mathcal{B}(\theta)", "rate": r"\text{Poisson}(\theta)", "life": r"\text{Exp}(\text{moyenne } \theta)"}[self.about]
        return [r"f(\theta \mid x) = \frac{f(\theta) \prod_i f(x_i \mid \theta)}{\int f(t) \prod_i f(x_i \mid t) \, dt}", rf"x_i \sim {f},\; n = {self.n}"]

    def report(self, laws, out):
        prior = laws[0]
        if self.give == "next":
            return [{"text": f"La prochaine mesure, en tenant compte à la fois du hasard et de ce qu'on ignore encore du paramètre, après {self.n} mesures."}]
        a, b = (float(v) for v in out.quantile(np.array([.025, .975])))
        p0, p1 = (float(v) for v in prior.quantile(np.array([.025, .975])))
        ends = min(span(prior, .01)[0], span(out)[0]), max(span(prior, .01)[1], span(out)[1])
        shrink = out.std / prior.std if prior.std else 1
        if self.about == "share":
            ends = 0.0, 1.0
        wide = self.about == "share" and (float(prior.quantile(np.array(.999))) > 1 or float(prior.quantile(np.array(.001))) < 0)
        return [{"stats": [["Après", out.mean], ["Avant", prior.mean], ["Mesures", self.n]]},
                {"text": f"À 95 %, le paramètre est entre {_n(a)} et {_n(b)}. Avant les mesures, entre {_n(p0)} et {_n(p1)}." + (f" L'incertitude est divisée par {_n(1 / shrink)}." if shrink < .99 and shrink > 0 else "")},
                *([{"text": "Attention : une proportion reste entre 0 et 1, et ton idée de départ en sort : prends une uniforme sur 0 et 1, ou une loi bêta."}] if wide else []),
                chart([line(*curve(prior, ends=ends), "avant"), line(*curve(out, ends=ends), "après")], "paramètre")]


def learned(prior, data, about="mean", sigma=1, give="parameter"):
    """Corrige `prior`, la loi d'un paramètre, avec des mesures. `about` : "mean" (moyenne de mesures d'écart-type sigma),
    "share" (proportion, mesures 0 ou 1), "rate" (nombre moyen par période) ou "life" (durée moyenne ; « 5+ » : encore en marche à 5).
    give="next" : loi de la prochaine mesure."""
    if about not in ("mean", "share", "rate", "life"):
        raise ValueError('Paramètre : choisis "mean", "share", "rate" ou "life".')
    if give not in ("parameter", "next"):
        raise ValueError('Donner : choisis "parameter" ou "next".')
    if not sigma > 0:
        raise ValueError("L'écart-type des mesures doit être positif.")
    data = _measures(data) if isinstance(data, str) else [(float(v), False) for v in data]
    return RV("made", (prior,), spec=Learned(about, data, float(sigma), give))


def _n(x):
    return f"{x:.4g}".replace(".", ",")
