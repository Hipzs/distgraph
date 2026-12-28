"""Apprendre à partir d'un tableau de données : régression, classement, groupes cachés, marge d'erreur, qualité d'un modèle.

Un tableau est une ligne tirée au hasard parmi les siennes : il se branche donc partout où passe un vecteur.
Les blocs d'apprentissage lisent le tableau entier, et rendent une loi : celle de la réponse prédite.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import stats
from scipy.special import expit, ndtr

from .engine import RV, NotExact, student
from .fit import _grid, _number
from .laws import Continuous, Discrete
from .metrics import chart, line, pct
from .processes import Made, _n

MAX_ROWS, MAX_COLS, MAX_LEVELS, FOLDS = 5000, 30, 12, 5
YES = ("1", "oui", "vrai", "yes", "true", "positif")
PLUG = "Branche un « Tableau de données » sur cette entrée."


class Column:
    """Une colonne : des nombres, ou des mots. `x` : ses valeurs ; `levels` : les mots possibles, None pour des nombres."""

    def __init__(self, name, cells, comma):
        self.name = name
        numbers = [_number(c, comma) for c in cells]
        known = [v is not None for v in numbers]
        if sum(known) >= .8 * max(1, sum(bool(c.strip()) for c in cells)) and any(known):
            self.levels, self.x, self.ok = None, np.array([np.nan if v is None else v for v in numbers], float), np.array(known)
        else:
            words = np.array([c.strip() for c in cells], object)
            self.x, self.ok, self.levels = words, np.array([bool(w) for w in words]), sorted({w for w in words if w})

    def keep(self, rows):
        self.x = self.x[rows]
        if self.levels is not None:
            self.levels = sorted(set(self.x))

    @property
    def kinds(self):
        """Les réponses possibles, en mots, si la colonne en a peu : sinon None."""
        if self.levels is not None:
            return self.levels
        v = np.unique(self.x)
        return [_n(t) for t in v] if len(v) <= 2 else None

    def words(self):
        return self.x if self.levels is not None else np.array([_n(v) for v in self.x], object)

    def codes(self):
        """Des nombres pour le fil : oui = 1 et non = 0, ou 1, 2, 3… dans l'ordre alphabétique."""
        if self.levels is None:
            return self.x, None
        if len(self.levels) == 2:
            one = _yes(self.levels)
            return (self.x == one).astype(float), {one: 1, next(w for w in self.levels if w != one): 0}
        at = {w: k for k, w in enumerate(self.levels, 1)}
        return np.array([at[w] for w in self.x], float), at


def _yes(kinds):
    return next((k for k in kinds if k.lower() in YES), kinds[-1])


@lru_cache(32)
def read_table(text):
    """Texte -> (colonnes, lignes écartées). Une ligne à laquelle il manque une case est écartée."""
    if not text.strip():
        raise ValueError("Tableau vide : colle tes données, avec le nom des colonnes sur la première ligne.")
    names, rows, comma = _grid(text)
    if len(names) > MAX_COLS:
        raise ValueError(f"Au plus {MAX_COLS} colonnes (reçu : {len(names)}).")
    if len(rows) > MAX_ROWS:
        raise ValueError(f"Au plus {MAX_ROWS} lignes (reçu : {len(rows)}).")
    if len(rows) < 2:
        raise ValueError("Il faut au moins 2 lignes de données sous le nom des colonnes.")
    columns = [Column(name, [r[j] if j < len(r) else "" for r in rows], comma) for j, name in enumerate(names)]
    full = np.logical_and.reduce([c.ok for c in columns])
    if full.sum() < 2:
        raise ValueError("Presque toutes les lignes ont une case vide : il en faut au moins 2 complètes.")
    for c in columns:
        c.keep(full)
    return columns, int((~full).sum())


class Table(Made):
    nature = "discrete"

    def __init__(self, text):
        self.columns, self.lost = read_table(text)
        self.dim, self.n = len(self.columns), len(self.columns[0].x)
        self.X = np.column_stack([c.codes()[0] for c in self.columns])

    def component(self, i, law):
        v, count = np.unique(self.X[:, i], return_counts=True)
        return Discrete(v, count / self.n)

    def draw(self, take, law, n, rng):
        return self.X[rng.integers(self.n, size=n)]

    def report(self, laws, out):
        rows, codes = [], []
        for k, c in enumerate(self.columns, 1):
            if c.levels is None:
                rows.append([f"{k}. {c.name}", _n(c.x.mean()), f"{_n(c.x.min())} à {_n(c.x.max())}"])
            else:
                rows.append([f"{k}. {c.name}", "des mots", ", ".join(c.levels[:4]) + ("…" if len(c.levels) > 4 else "")])
                if len(c.levels) <= 6:
                    codes.append(f"« {c.name} » : " + ", ".join(f"{v} pour {w}" for w, v in c.codes()[1].items()))
        return [{"stats": [["Lignes", self.n], ["Colonnes", self.dim]]},
                *([{"text": f"Attention : {self.lost} ligne{'s' * (self.lost > 1)} avec une case vide ou illisible, mise{'s' * (self.lost > 1)} de côté."}] if self.lost else []),
                {"table": {"head": ["Colonne", "Moyenne", "Valeurs"], "rows": rows}},
                {"text": "Le fil porte une ligne tirée au hasard, un élément par colonne." + (" Les mots y deviennent des nombres. " + " ; ".join(codes) + "." if codes else "")}]


def data_table(text):
    """Un tableau (CSV, ou collé d'un tableur) : la première ligne donne le nom des colonnes."""
    return RV("made", (), spec=Table(str(text)))


# --- choix des colonnes ----------------------------------------------------------------
def _table(rv):
    spec = rv.params.get("spec") if isinstance(rv, RV) and rv.op == "made" else None
    if not isinstance(spec, Table):
        raise ValueError(PLUG)
    return spec


def _find(table, name):
    want = name.strip().lower()
    for c in table.columns:
        if c.name.lower() == want:
            return c
    raise ValueError(f"Pas de colonne « {name.strip()} ». Colonnes : " + ", ".join(c.name for c in table.columns) + ".")


def _choose(table, target, using, fits, lack):
    """(colonne à prédire, colonnes utilisées). Sans précision : la dernière qui convient, d'après toutes les autres."""
    if target.strip():
        y = _find(table, target)
        if not fits(y):
            raise ValueError(f"« {y.name} » : {lack}")
    else:
        y = next((c for c in reversed(table.columns) if fits(c)), None)
        if y is None:
            raise ValueError("Aucune colonne ne convient : " + lack)
    picked = [_find(table, t) for t in using.replace("\n", ";").split(";") if t.strip()] or [c for c in table.columns if c is not y]
    if y in picked:
        raise ValueError(f"« {y.name} » est la colonne à prédire : elle ne peut pas servir à la prédiction.")
    if not picked:
        raise ValueError("Il faut au moins une autre colonne pour prédire.")
    return y, picked


def _numeric(c):
    return c.levels is None and len(np.unique(c.x)) > 2


def _binary(c):
    return c.kinds is not None and len(c.kinds) == 2


def _classes(c):
    return c.kinds is not None and 2 <= len(c.kinds) <= MAX_LEVELS


ONE_NUMBER = "il faut des nombres, avec plus de deux valeurs différentes."
TWO_KINDS = "il faut exactement deux réponses possibles, comme oui et non."
SOME_KINDS = f"il faut de 2 à {MAX_LEVELS} réponses possibles, écrites en mots, ou 0 et 1."


def _given(columns, at):
    """Les valeurs connues du nouveau cas, une par colonne utilisée. Rien d'écrit : un cas ordinaire du tableau."""
    at = list(at)
    if at and len(at) != len(columns):
        raise ValueError(f"Valeurs connues : il en faut {len(columns)}, dans cet ordre : " + " ; ".join(c.name for c in columns) + f". Reçu : {len(at)}.")
    out, far = [], []
    for k, c in enumerate(columns):
        if c.levels is None:
            v = float(np.median(c.x)) if not at else at[k]
            if isinstance(v, str):
                v = _number(v, True)
            if v is None or not np.isfinite(v := float(v)):
                raise ValueError(f"Valeurs connues : « {c.name} » attend un nombre.")
            if not c.x.min() <= v <= c.x.max():
                far.append(f"{c.name} = {_n(v)} (tes données vont de {_n(c.x.min())} à {_n(c.x.max())})")
            out.append(v)
        else:
            words, count = np.unique(c.x.astype(str), return_counts=True)
            v = str(words[count.argmax()]) if not at else at[k] if isinstance(at[k], str) else _n(float(at[k]))
            found = next((w for w in c.levels if w.lower() == v.strip().lower()), None)
            if found is None:
                raise ValueError(f"« {c.name} » n'a jamais valu « {v} ». Valeurs vues : {', '.join(c.levels[:8])}.")
            out.append(found)
    return out, far


def _case(columns, values, far):
    text = ", ".join(f"{c.name} = {v if isinstance(v, str) else _n(v)}" for c, v in zip(columns, values))
    out = [{"text": f"Cas étudié : {text}."}]
    if far:
        out.append({"text": "Attention : " + " ; ".join(far) + ". Le modèle devine hors de ce qu'il a vu."})
    return out


# --- modèles ---------------------------------------------------------------------------
class Design:
    """Colonnes -> matrice de nombres, centrée et réduite : une colonne de mots devient une case oui ou non par mot, sauf le premier."""

    def __init__(self, columns):
        self.columns, self.names = columns, []
        for c in columns:
            if c.levels is not None and len(c.levels) > MAX_LEVELS:
                raise ValueError(f"« {c.name} » a {len(c.levels)} mots différents : au plus {MAX_LEVELS}. Choisis d'autres colonnes.")
            self.names += [c.name] if c.levels is None else [f"{c.name} : {w}" for w in c.levels[1:]]
        raw = self.raw([c.x for c in columns])
        self.mid, self.wide = raw.mean(0), raw.std(0)
        flat = self.wide <= 1e-12 * np.maximum(1, np.abs(self.mid))
        if flat.any():
            raise ValueError(f"« {self.names[int(flat.argmax())]} » a toujours la même valeur : elle n'apprend rien. Retire-la.")
        self.X = self.scale(raw)
        if np.linalg.matrix_rank(self.X, tol=1e-8 * np.sqrt(len(self.X))) < self.X.shape[1]:
            raise ValueError("Des colonnes disent exactement la même chose (l'une se calcule avec les autres), ou il y a trop peu de lignes. Choisis moins de colonnes.")

    def raw(self, cells):
        out = []
        for c, x in zip(self.columns, cells):
            x = np.atleast_1d(np.asarray(x, object if c.levels is not None else float))
            out += [x.astype(float)] if c.levels is None else [(x == w).astype(float) for w in c.levels[1:]]
        return np.column_stack(out)

    def scale(self, raw):
        return np.column_stack([np.ones(len(raw)), (raw - self.mid) / self.wide])

    def slopes(self, b, cov):
        """Effet de +1 sur chaque colonne d'origine, et son erreur type."""
        return b[1:] / self.wide, np.sqrt(np.diag(cov)[1:]) / self.wide


def _logistic(X, y):
    """Maximum de vraisemblance. Deux groupes parfaitement séparés le rendent infini : on retient alors les coefficients. -> (b, cov, séparés ?)"""
    for ridge in (0.0, 1.0):
        hold = ridge * np.eye(X.shape[1])
        hold[0, 0] = 0
        b, H = np.zeros(X.shape[1]), None
        for _ in range(60):
            p = expit(X @ b)
            H = X.T @ (X * (p * (1 - p))[:, None]) + hold + 1e-10 * np.eye(len(b))
            step = np.linalg.solve(H, X.T @ (y - p) - hold @ b)
            step *= min(1, 4 / max(np.abs(step).max(), 1e-300))
            b = b + step
            if np.abs(step).max() < 1e-9:
                break
        if ridge or np.abs(step).max() < 1e-6 and np.abs(b).max() < 25:
            return b, np.linalg.inv(H), bool(ridge)


class NaiveBayes:
    """Chaque colonne donne un indice à part : une normale par réponse pour des nombres, des fréquences pour des mots."""

    def __init__(self, columns, cells, y, kinds):
        self.kinds, self.columns = kinds, columns
        self.share = np.array([(y == k).mean() for k in kinds])
        self.parts = []
        for c, x in zip(columns, cells):
            if c.levels is None and len(np.unique(c.x)) > 2:
                floor = 1e-3 * x.std() + 1e-9
                self.parts.append(("n", [(x[y == k].mean(), max(x[y == k].std(ddof=1) if (y == k).sum() > 1 else x.std(), floor)) if (y == k).any() else (x.mean(), x.std() + floor) for k in kinds]))
            else:
                seen = c.levels if c.levels is not None else list(np.unique(c.x))
                self.parts.append(("w", {w: [((x[y == k] == w).sum() + 1) / ((y == k).sum() + len(seen)) for k in kinds] for w in seen}))

    def clues(self, cells):
        """Log-vraisemblance de chaque case, par colonne, par ligne et par réponse."""
        out = []
        for (kind, part), x in zip(self.parts, cells):
            x = np.atleast_1d(x)
            if kind == "n":
                out.append(np.column_stack([stats.norm.logpdf(x.astype(float), m, s) for m, s in part]))
            else:
                out.append(np.log([part.get(v, [1 / len(part)] * len(self.kinds)) for v in x]))
        return np.array(out)

    def chances(self, cells):
        with np.errstate(divide="ignore"):
            score = self.clues(cells).sum(0) + np.log(self.share)
        score -= score.max(1, keepdims=True)
        p = np.exp(score)
        return p / p.sum(1, keepdims=True)


# --- prédire un nombre -----------------------------------------------------------------
class Line(Made):
    def __init__(self, table, target, using, at, give):
        self.y, self.columns = _choose(table, target, using, _numeric, ONE_NUMBER)
        self.give = give
        self.at, self.far = _given(self.columns, at)
        self.design = d = Design(self.columns)
        y = self.y.x
        self.n, k = d.X.shape
        if self.n < k + 3:
            raise ValueError(f"Trop peu de lignes : {self.n}, et il en faut au moins {k + 3} pour autant de colonnes.")
        self.inner = np.linalg.inv(d.X.T @ d.X)
        self.b = self.inner @ d.X.T @ y
        gap = y - d.X @ self.b
        self.df, self.s = self.n - k, float(np.sqrt(gap @ gap / (self.n - k)))
        self.r2 = 1 - gap @ gap / ((y - y.mean()) ** 2).sum()
        self.middle, self.wide = (float(v[0]) for v in self.predict([[v] for v in self.at]))
        self.exact = self.wide <= 1e-10 * max(1, np.abs(y).max())
        self.nature = "point" if self.exact else "continuous"

    def predict(self, cells, give=None):
        X = self.design.scale(self.design.raw(cells))
        return X @ self.b, self.s * np.sqrt(((give or self.give) == "next") + np.einsum("ij,jk,ik->i", X, self.inner, X))

    def law(self, law):
        return Discrete.point(self.middle) if self.exact else student(self.df, self.middle, self.wide).params["law"]

    def draw(self, take, law, n, rng):
        return self.middle + self.wide * rng.standard_t(self.df, n)

    def lines(self, law):
        size = r"s \sqrt{1 + x^\top (X^\top X)^{-1} x}" if self.give == "next" else r"s \sqrt{x^\top (X^\top X)^{-1} x}"
        return [rf"Y \sim t_{{{self.df}}}\left(x^\top \hat\beta,\; {size}\right)", r"\hat\beta = (X^\top X)^{-1} X^\top y"]

    def report(self, laws, out):
        d, q = self.design, float(stats.t.ppf(.975, self.df))
        slope, err = d.slopes(self.b, self.s ** 2 * self.inner)
        start = self.b[0] - (self.b[1:] * d.mid / d.wide).sum()
        lo, hi = self.middle - q * self.wide, self.middle + q * self.wide
        what = "une nouvelle valeur" if self.give == "next" else "la moyenne de tous les cas semblables"
        parts = [{"stats": [[f"{self.y.name}, prévu", self.middle], ["Part expliquée (R²)", pct(max(0, self.r2))]]},
                 *_case(self.columns, self.at, self.far),
                 {"text": f"À 95 %, {what} est entre {_n(lo)} et {_n(hi)}."},
                 {"title": "Effet de chaque colonne"},
                 {"table": {"head": ["Colonne", "Effet de +1", "À 95 %"], "rows": [["Départ", _n(start), ""]] + [[t, _n(v), f"{_n(v - q * e)} à {_n(v + q * e)}"] for t, v, e in zip(d.names, slope, err)]}}]
        vague = [t for t, v, e in zip(d.names, slope, err) if abs(v) < q * e]
        if vague:
            parts.append({"text": "Effet incertain, peut-être nul : " + ", ".join(vague) + "."})
        if len(self.columns) == 1 and self.columns[0].levels is None:
            x = self.columns[0].x
            t = np.linspace(min(x.min(), self.at[0]), max(x.max(), self.at[0]), 60)
            m, w = self.predict([t], "next")
            parts += [{"title": "Les données et la droite"},
                      chart([line(t, m, "droite", bold=True), line(x, self.y.x, "données", points=True)], self.columns[0].name, ylab=self.y.name, bands=[{"x": t.tolist(), "lo": (m - q * w).tolist(), "hi": (m + q * w).tolist(), "of": 0}]),
                      {"text": "Zone claire : 95 % des nouvelles valeurs y tombent, si la relation est bien une droite."}]
        else:
            m = d.X @ self.b
            ends = [min(m.min(), self.y.x.min()), max(m.max(), self.y.x.max())]
            parts += [{"title": "Prévu et réel, ligne par ligne"}, chart([line(ends, ends, "prévision parfaite", dash=True), line(m, self.y.x, "données", points=True)], "prévu", ylab="réel")]
        return parts


def linear_fit(table, target="", using="", at=(), give="next"):
    """Prédit un nombre par une droite (moindres carrés). `at` : les valeurs connues du nouveau cas, dans l'ordre des colonnes.
    give="next" : loi d'une nouvelle valeur ; "mean" : loi de la moyenne des cas semblables."""
    if give not in ("next", "mean"):
        raise ValueError('Donner : choisis "next" ou "mean".')
    return RV("made", (), spec=Line(_table(table), target, using, at, give))


# --- prédire une réponse ---------------------------------------------------------------
def _wanted(kinds, wanted):
    if not wanted.strip():
        return _yes(kinds)
    found = next((k for k in kinds if k.lower() == wanted.strip().lower()), None)
    if found is None:
        raise ValueError(f"Réponse étudiée : « {wanted.strip()} » n'est pas dans la colonne. Choix : {', '.join(kinds)}.")
    return found


class YesNo(Made):
    """Sort 1 si la réponse est celle étudiée, avec la chance `p` donnée par le modèle."""
    nature = "discrete"

    def law(self, law):
        return Discrete([1, 0], [self.p, 1 - self.p])

    def draw(self, take, law, n, rng):
        return (rng.random(n) < self.p).astype(float)


class Logistic(YesNo):
    def __init__(self, table, target, using, at, wanted):
        self.y, self.columns = _choose(table, target, using, _binary, TWO_KINDS)
        self.one = _wanted(self.y.kinds, wanted)
        self.at, self.far = _given(self.columns, at)
        self.design = d = Design(self.columns)
        self.seen = (self.y.words() == self.one).astype(float)
        if len(self.seen) < d.X.shape[1] + 3:
            raise ValueError(f"Trop peu de lignes : {len(self.seen)}, et il en faut au moins {d.X.shape[1] + 3} pour autant de colonnes.")
        self.b, self.cov, self.split = _logistic(d.X, self.seen)
        x = d.scale(d.raw([[v] for v in self.at]))[0]
        self.score, self.error = float(x @ self.b), float(np.sqrt(x @ self.cov @ x))
        self.p = float(expit(self.score))

    def lines(self, law):
        return [rf"P(Y=1) = \frac{{1}}{{1+e^{{-x^\top \hat\beta}}}} \approx {self.p:.4g}".replace(".", "{,}"), r"\hat\beta \text{ : maximum de vraisemblance}"]

    def report(self, laws, out):
        d = self.design
        slope, err = d.slopes(self.b, self.cov)
        lo, hi = expit(self.score - 1.96 * self.error), expit(self.score + 1.96 * self.error)
        parts = [{"stats": [[f"Chance de « {self.one} »", pct(self.p)], ["Dans tout le tableau", pct(self.seen.mean())]]}, *_case(self.columns, self.at, self.far)]
        if self.split:
            parts.append({"text": "Attention : une droite sépare parfaitement les deux réponses dans ce tableau. Les chances ont été modérées exprès ; il faudrait plus de lignes."})
        parts += [{"text": f"À 95 %, cette chance est entre {_n(100 * lo)} % et {_n(100 * hi)} %."}, {"title": "Effet de chaque colonne"},
                  {"table": {"head": ["Colonne", "Cote multipliée par", "À 95 %"], "rows": [[t, _n(np.exp(v)), f"{_n(np.exp(v - 1.96 * e))} à {_n(np.exp(v + 1.96 * e))}"] for t, v, e in zip(d.names, slope, err)]}},
                  {"text": "La cote est le rapport entre la chance de oui et celle de non : 75 % fait une cote de 3. Au-dessus de 1, la colonne augmente la chance ; en dessous, elle la baisse. C'est l'effet de +1."}]
        if len(self.columns) == 1 and self.columns[0].levels is None:
            x = self.columns[0].x
            t = np.linspace(min(x.min(), self.at[0]), max(x.max(), self.at[0]), 80)
            X = d.scale(d.raw([t]))
            m, w = X @ self.b, 1.96 * np.sqrt(np.einsum("ij,jk,ik->i", X, self.cov, X))
            parts += [{"title": "La chance selon la colonne"}, chart([line(t, expit(m), "chance prévue", bold=True), line(x, self.seen, "données", points=True)], self.columns[0].name, unit="%", bands=[{"x": t.tolist(), "lo": expit(m - w).tolist(), "hi": expit(m + w).tolist(), "of": 0}])]
        return parts


def logistic_fit(table, target="", using="", at=(), wanted=""):
    """Chance d'une réponse à deux choix (régression logistique). Sort 1 avec cette chance, sinon 0."""
    return RV("made", (), spec=Logistic(_table(table), target, using, at, wanted))


class Bayes(YesNo):
    def __init__(self, table, target, using, at, wanted):
        self.y, self.columns = _choose(table, target, using, _classes, SOME_KINDS)
        kinds = self.y.kinds
        self.one = _wanted(kinds, wanted)
        self.at, self.far = _given(self.columns, at)
        self.model = NaiveBayes(self.columns, [c.x for c in self.columns], self.y.words(), kinds)
        self.cells = [np.array([v], object if isinstance(v, str) else float) for v in self.at]
        self.all = self.model.chances(self.cells)[0]
        self.p = float(self.all[kinds.index(self.one)])

    def lines(self, law):
        return [r"P(Y=1 \mid x) = \frac{P(Y=1) \prod_j f_j(x_j \mid 1)}{\sum_k P(Y=k) \prod_j f_j(x_j \mid k)}" + rf" \approx {self.p:.4g}".replace(".", "{,}")]

    def report(self, laws, out):
        k, kinds, clues = self.model.kinds.index(self.one), self.model.kinds, np.exp(self.model.clues(self.cells)[:, 0, :])
        rest = np.array([self.model.share[j] if j != k else 0 for j in range(len(kinds))])
        weight = clues[:, k] / np.maximum(clues @ rest / rest.sum(), 1e-300)
        say = lambda w: f"{_n(w)} fois plus" if w >= 1 else f"{_n(1 / w)} fois moins"
        parts = [{"stats": [[f"Chance de « {self.one} »", pct(self.p)], ["Avant tout indice", pct(self.model.share[k])]]}, *_case(self.columns, self.at, self.far),
                 {"title": "Ce que dit chaque indice"},
                 {"table": {"head": ["Colonne", "Valeur", f"Vue avec « {self.one} »"], "rows": [[c.name, v if isinstance(v, str) else _n(v), say(w)] for c, v, w in zip(self.columns, self.at, weight)]}}]
        if len(kinds) > 2:
            parts += [{"title": "Toutes les réponses"}, {"table": {"head": ["Réponse", "Avant", "Après"], "rows": [[t, pct(a), pct(b)] for t, a, b in zip(kinds, self.model.share, self.all)]}}]
        return parts + [{"text": "« Naïf » : les indices sont supposés indépendants une fois la réponse connue. S'ils disent la même chose, la chance devient trop tranchée."}]


def bayes_class(table, target="", using="", at=(), wanted=""):
    """Chance d'une réponse par la formule de Bayes, chaque colonne étant un indice indépendant. Sort 1 avec cette chance, sinon 0."""
    return RV("made", (), spec=Bayes(_table(table), target, using, at, wanted))


# --- groupes cachés --------------------------------------------------------------------
def _groups(x, k):
    """Mélange de k normales, par l'algorithme EM, depuis plusieurs départs -> (log-vraisemblance, parts, centres, écarts)."""
    rng, floor, best = np.random.default_rng(0), (.03 * x.std()) ** 2, None
    for start in range(1 if k == 1 else 8):
        m = np.quantile(x, (np.arange(k) + .5) / k) if not start else np.sort(rng.choice(x, k, replace=False))
        w, v, last = np.full(k, 1 / k), np.full(k, x.var() / k ** 2 + floor), -np.inf
        for _ in range(500):
            d = np.log(w) - .5 * (np.log(2 * np.pi * v) + (x[:, None] - m) ** 2 / v)
            top = d.max(1, keepdims=True)
            r = np.exp(d - top)
            total = r.sum(1, keepdims=True)
            score, r = float((top + np.log(total)).sum()), r / total
            size = r.sum(0) + 1e-9
            w, m = size / size.sum(), (r * x[:, None]).sum(0) / size
            v = np.maximum((r * (x[:, None] - m) ** 2).sum(0) / size, floor)
            if score - last < 1e-7 * abs(score):
                break
            last = score
        if best is None or score > best[0]:
            order = m.argsort()
            best = score, w[order], m[order], np.sqrt(v[order])
    return best


@lru_cache(64)
def _hidden(values, k):
    x = np.array(values)
    tries = [k] if k else range(1, min(6, len(x) // 5) + 1)
    found = {j: _groups(x, j) for j in tries}
    cost = {j: (3 * j - 1) * np.log(len(x)) - 2 * f[0] for j, f in found.items()}
    return found[min(cost, key=cost.get)]


class Hidden(Made):
    cost = 2

    def __init__(self, table, column, k):
        c = _find(table, column) if column.strip() else next((c for c in table.columns if _numeric(c)), None)
        if c is None or not _numeric(c):
            raise ValueError((f"« {c.name} » : " if c else "") + ONE_NUMBER)
        if len(c.x) < max(10, 5 * k):
            raise ValueError(f"Trop peu de lignes : {len(c.x)}, et il en faut au moins {max(10, 5 * k)}.")
        self.c, self.auto = c, not k
        _, self.w, self.m, self.s = _hidden(tuple(c.x), k)

    def law(self, law):
        w, m, s = self.w, self.m, self.s
        at = lambda x: np.asarray(x, float)[..., None]
        mean = float(w @ m)
        return Continuous(lambda x: ndtr((at(x) - m) / s) @ w, -np.inf, np.inf, mean=mean, std=float(np.sqrt(w @ (s ** 2 + (m - mean) ** 2))), S=lambda x: ndtr((m - at(x)) / s) @ w, cost=len(w))

    def draw(self, take, law, n, rng):
        k = rng.choice(len(self.w), n, p=self.w)
        return rng.normal(self.m[k], self.s[k])

    def lines(self, law):
        return [rf"f(x) = \sum_{{k=1}}^{{{len(self.w)}}} w_k \, \mathcal{{N}}(x;\, \mu_k,\, \sigma_k^2)"]

    def report(self, laws, out):
        k = len(self.w)
        lo, hi = float(min(self.c.x.min(), (self.m - 2.5 * self.s).min())), float(max(self.c.x.max(), (self.m + 2.5 * self.s).max()))
        t = np.linspace(lo, hi, 240)
        each = [w * stats.norm.pdf(t, m, s) for w, m, s in zip(self.w, self.m, self.s)]
        tall, edges = np.histogram(self.c.x, bins=int(np.clip(2 * len(self.c.x) ** .5, 6, 40)), density=True)
        steps = line(np.repeat(edges, 2), np.concatenate([[0], np.repeat(tall, 2), [0]]), "données", thin=True)
        return [{"stats": [["Groupes trouvés" if self.auto else "Groupes demandés", k], ["Lignes", len(self.c.x)]]},
                {"table": {"head": ["Groupe", "Part", "Centre", "Écart-type"], "rows": [[str(j), pct(w), _n(m), _n(s)] for j, (w, m, s) in enumerate(zip(self.w, self.m, self.s), 1)]}},
                {"title": "Les données et les groupes"}, chart([line(t, sum(each), "ensemble", bold=True), steps, *([line(t, y, f"groupe {j}", dash=True) for j, y in enumerate(each, 1)] if k > 1 else [])], self.c.name),
                {"text": ("Le nombre de groupes est celui qui explique le mieux les données sans en ajouter pour rien (critère BIC). " if self.auto else "") + "Chaque groupe est supposé suivre une loi normale."}]


def hidden_groups(table, column="", groups=0):
    """Retrouve des groupes cachés dans une colonne : un mélange de lois normales. groups=0 : leur nombre est choisi tout seul."""
    return RV("made", (), spec=Hidden(_table(table), column, int(groups)))


# --- marge d'erreur par rééchantillonnage ----------------------------------------------
WHAT = {"mean": "la moyenne", "median": "la médiane", "std": "l'écart-type", "corr": "la corrélation"}


def _corr(a, b):
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    with np.errstate(all="ignore"):
        return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


class Bootstrap(Made):
    cost = 20

    def __init__(self, table, column, what, other):
        self.c = _find(table, column) if column.strip() else next((c for c in reversed(table.columns) if c.levels is None), table.columns[-1])
        if self.c.levels is not None and len(self.c.levels) != 2:
            raise ValueError(f"« {self.c.name} » : il faut des nombres, ou deux réponses comme oui et non.")
        self.what, self.x, self.z = what, self.c.codes()[0], None
        if what == "corr":
            d = _find(table, other) if other.strip() else next((c for c in table.columns if c is not self.c and (c.levels is None or len(c.levels) == 2)), None)
            if d is None or d is self.c:
                raise ValueError("Corrélation : il faut une deuxième colonne, différente de la première.")
            if d.levels is not None and len(d.levels) != 2:
                raise ValueError(f"« {d.name} » : il faut des nombres, ou deux réponses comme oui et non.")
            self.d, self.z = d, d.codes()[0]
        if len(self.x) < 5:
            raise ValueError(f"Trop peu de lignes : {len(self.x)}, et il en faut au moins 5.")
        if np.ptp(self.x) == 0 or self.z is not None and np.ptp(self.z) == 0:
            raise ValueError("Une colonne a toujours la même valeur : il n'y a rien à estimer.")
        self.value = float(self.of(self.x, self.z))

    def of(self, x, z):
        return _corr(x, z) if self.what == "corr" else x.mean(-1) if self.what == "mean" else np.median(x, -1) if self.what == "median" else x.std(-1, ddof=1)

    def tries(self):
        return max(2000, 15_000_000 // len(self.x))          # un grand tableau coûte cher à retirer

    def draw(self, take, law, n, rng):
        m = len(self.x)
        size, out = min(n, self.tries()), []
        while sum(map(len, out)) < size:
            i = rng.integers(m, size=(min(size, 2_000_000 // m + 1), m))
            got = self.of(self.x[i], None if self.z is None else self.z[i])
            out.append(got[np.isfinite(got)])
        out = np.concatenate(out)[:size]
        return out if size == n else np.concatenate([out, rng.choice(out, n - size)])

    def report(self, laws, out):
        a, b = (float(v) for v in out.quantile(np.array([.025, .975])))
        name = f"{WHAT[self.what]} de « {self.c.name} »" + (f" avec « {self.d.name} »" if self.what == "corr" else "")
        parts = [{"stats": [["Dans tes données", self.value], ["Marge à 95 %", f"{_n(a)} à {_n(b)}"]]},
                 {"text": f"Avec {len(self.x)} lignes, {name} vaut {_n(self.value)}. À 95 %, la vraie valeur est entre {_n(a)} et {_n(b)}."},
                 {"text": f"Chaque essai retire {len(self.x)} lignes au hasard dans ton tableau, en les remettant à chaque fois, et refait le calcul."}]
        if self.tries() < len(out.samples):
            parts.append({"text": f"Le tableau est grand : le calcul se limite à {self.tries()} essais différents. Le dernier chiffre peut bouger un peu."})
        if self.what == "corr" and a < 0 < b:
            parts.append({"text": "Zéro est dans la marge : le lien entre les deux colonnes n'est pas prouvé."})
        if len(self.x) < 15:
            parts.append({"text": f"Attention : avec {len(self.x)} lignes seulement, cette marge est souvent trop étroite."})
        return parts


def bootstrap(table, column="", what="mean", other=""):
    """Loi d'un résumé (mean, median, std, corr) quand on retire les lignes du tableau au hasard, avec remise."""
    if what not in WHAT:
        raise ValueError(f"Résumé inconnu : {what}. Choix : {', '.join(WHAT)}.")
    return RV("made", (), spec=Bootstrap(_table(table), column, what, other))


# --- qualité d'un modèle ---------------------------------------------------------------
class Quality(Made):
    """Chaque ligne est prédite par un modèle qui ne l'a pas vue (validation croisée)."""
    nature = "discrete"

    def __init__(self, table, target, using, model, wanted):
        if model == "auto":
            c = _find(table, target) if target.strip() else table.columns[-1]
            model = "linear" if _numeric(c) else "logistic" if _binary(c) else "bayes"
            target = c.name
        self.model = model
        self.y, self.columns = _choose(table, target, using, *{"linear": (_numeric, ONE_NUMBER), "logistic": (_binary, TWO_KINDS), "bayes": (_classes, SOME_KINDS)}[model])
        n = table.n
        if n < 10:
            raise ValueError(f"Trop peu de lignes : {n}, et il en faut au moins 10.")
        self.n, turn = n, np.empty(n, int)
        words = None if model == "linear" else self.y.words()
        # Chaque réponse est partagée entre les groupes, pour qu'aucun n'en soit privé.
        order = np.random.default_rng(0).permutation(n)
        turn[order if words is None else order[np.argsort(words[order], kind="stable")]] = np.arange(n) % FOLDS
        cells = [c.x for c in self.columns]
        if model != "bayes":
            design = Design(self.columns)
            if n - n // FOLDS - 1 < design.X.shape[1] + 2:
                raise ValueError("Trop peu de lignes pour autant de colonnes : choisis moins de colonnes.")
        if model == "linear":
            self.pred, base, y = np.empty(n), np.empty(n), self.y.x
            for f in range(FOLDS):
                out = turn == f
                self.pred[out] = design.X[out] @ np.linalg.lstsq(design.X[~out], y[~out], rcond=None)[0]
                base[out] = y[~out].mean()
            self.miss, self.base = np.abs(y - self.pred), float(np.abs(y - base).mean())
            self.r2 = 1 - ((y - self.pred) ** 2).sum() / ((y - base) ** 2).sum()
            return
        self.kinds = self.y.kinds
        self.one = _wanted(self.kinds, wanted)
        self.words, self.chance = words, np.empty((n, len(self.kinds)))
        for f in range(FOLDS):
            out = turn == f
            if model == "bayes":
                self.chance[out] = NaiveBayes(self.columns, [x[~out] for x in cells], words[~out], self.kinds).chances([x[out] for x in cells])
            else:
                p = expit(design.X[out] @ _logistic(design.X[~out], (words[~out] == self.kinds[1]).astype(float))[0])
                self.chance[out] = np.column_stack([1 - p, p])
        self.pred = np.array(self.kinds, object)[self.chance.argmax(1)]
        self.miss = (self.pred != words).astype(float)
        self.base = 1 - max((words == k).mean() for k in self.kinds)

    def law(self, law):
        v, count = np.unique(self.miss, return_counts=True)
        return Discrete(v, count / self.n)

    def draw(self, take, law, n, rng):
        return rng.choice(self.miss, n)

    def lines(self, law):
        return [r"\frac{1}{n} \sum_i |y_i - \hat y_{-i}|" if self.model == "linear" else r"\frac{1}{n} \sum_i \mathbf{1}(\hat y_{-i} \ne y_i)", r"\hat y_{-i} \text{ : prédiction sans avoir vu la ligne } i"]

    def report(self, laws, out):
        rate, how = float(self.miss.mean()), {"text": f"Les {self.n} lignes sont partagées en {FOLDS} groupes. Chaque groupe est prédit par un modèle appris sur les {FOLDS - 1} autres : il n'a donc jamais vu les réponses."}
        better = rate < self.base * .98
        if self.model == "linear":
            ends = [float(min(self.pred.min(), self.y.x.min())), float(max(self.pred.max(), self.y.x.max()))]
            return [{"stats": [["Erreur moyenne", rate], ["Sans modèle", self.base], ["Part expliquée (R²)", pct(self.r2) if self.r2 > 0 else "aucune"]]},
                    {"text": f"Le modèle se trompe de {_n(rate)} en moyenne sur « {self.y.name} ». " + (f"Dire toujours la moyenne donnerait {_n(self.base)}." if better else f"Attention : dire toujours la moyenne ferait aussi bien ({_n(self.base)}). Ce modèle n'apprend rien d'utile.")}, how,
                    {"title": "Prévu sans l'avoir vu, et réel"}, chart([line(ends, ends, "prévision parfaite", dash=True), line(self.pred, self.y.x, "données", points=True)], "prévu", ylab="réel")]
        count = lambda real, said: int(((self.words == real) & (self.pred == said)).sum())
        parts = [{"stats": [["Réponses fausses", pct(rate)], ["Sans modèle", pct(self.base)]]},
                 {"text": f"Le modèle se trompe sur {int(self.miss.sum())} lignes sur {self.n}. " + ("Répondre toujours la plus fréquente donnerait " + _n(100 * self.base) + " % d'erreurs." if better else f"Attention : répondre toujours la plus fréquente ferait aussi bien ({_n(100 * self.base)} % d'erreurs). Ce modèle n'apprend rien d'utile.")}, how,
                 {"title": "Où il se trompe"}, {"table": {"head": ["Vraie réponse", *(f"dit {k}" for k in self.kinds)], "rows": [[r, *(count(r, s) for s in self.kinds)] for r in self.kinds]}}]
        real, p = self.words == self.one, self.chance[:, self.kinds.index(self.one)]
        order = np.unique(p)[::-1]
        up = np.array([0, *((p[real, None] >= order).mean(0))])
        side = np.array([0, *((p[~real, None] >= order).mean(0))])
        area = float((np.diff(side) * (up[1:] + up[:-1]) / 2).sum())
        parts += [{"title": f"Courbe ROC pour « {self.one} »"}, chart([line(side, up, "modèle", bold=True), line([0, 1], [0, 1], "au hasard", dash=True)], "fausses alertes", ylab="vrais repérés", unit="%"),
                  {"text": f"Aire sous la courbe : {_n(area)}. Au hasard elle vaut 0,5, et 1 pour un modèle parfait. C'est la chance qu'un cas « {self.one} » reçoive une chance plus haute qu'un autre cas."}]
        bins = [(a, b, (p >= a) & (p < b if b < 1 else p <= 1)) for a, b in ((0, .25), (.25, .5), (.5, .75), (.75, 1))]
        rows = [[f"{100 * a:.0f} à {100 * b:.0f} %", int(k.sum()), pct(real[k].mean())] for a, b, k in bins if k.any()]
        return parts + [{"title": "Les chances annoncées sont-elles justes ?"}, {"table": {"head": ["Chance annoncée", "Lignes", f"Vraiment « {self.one} »"], "rows": rows}}]


def model_quality(table, target="", using="", model="auto", wanted=""):
    """Erreur d'un modèle sur des lignes qu'il n'a pas vues : écart absolu pour un nombre, 1 si la réponse est fausse sinon.
    model : "linear", "logistic", "bayes", ou "auto" selon la colonne à prédire."""
    if model not in ("auto", "linear", "logistic", "bayes"):
        raise ValueError(f"Modèle inconnu : {model}.")
    return RV("made", (), spec=Quality(_table(table), target, using, model, wanted))
