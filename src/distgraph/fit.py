"""Des mesures (CSV) aux lois : lecture du fichier, puis ajustement par maximum de vraisemblance.

Seules les lois du bloc « Variable aléatoire » sont proposées, avec leurs réglages, pour devenir un bloc en un clic.
"""
from __future__ import annotations

import csv
import io
import math

import numpy as np
from scipy import stats

MAX_VALUES = 200_000
SUMMARY = 1000              # au-delà de MAX_TABLE valeurs différentes, on garde autant de quantiles
MAX_TABLE = 300             # valeurs différentes qu'une « Loi discrète (table) » peut garder


def _number(cell, comma):
    t = cell.strip().removesuffix("+").replace("\u202f", "").replace("\xa0", "").replace(" ", "")
    try:
        x = float(t.replace(",", ".") if comma else t)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def read_columns(text):
    return _parse(text)[:2]


def _grid(text):
    """(noms des colonnes, lignes de cases, virgule décimale ?). Séparateur et titres sont devinés."""
    text = text.lstrip("\ufeff")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Ce fichier est vide.")
    head = lines[:50]
    sep = next((s for s in ";\t" if sum(s in line for line in head) > len(head) / 2), None)
    if sep is None:
        # « 1,5 » seul sur chaque ligne est un nombre, pas deux colonnes ; « 1.5,2.5 » a deux colonnes.
        body = head[1:] or head
        one = all(line.count(",") <= 1 and _number(line, True) is not None for line in body) and any("," in line for line in body) and ("," not in head[0] or _number(head[0], True) is not None)
        sep = None if one else "," if sum("," in line for line in head) > len(head) / 2 else None
        rows = [[line] for line in lines] if sep is None else list(csv.reader(io.StringIO("\n".join(lines)), delimiter=sep))
        comma = sep is None
    else:
        rows, comma = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=sep)), True
    first = [c.strip() for c in rows[0]]
    titled = not any(_number(c, comma) is not None for c in first)
    width = max(map(len, rows))
    names = []
    for j in range(width):
        name = first[j] if titled and j < len(first) and first[j] else f"Colonne {j + 1}"
        while name in names:
            name += " (bis)"
        names.append(name)
    return names, rows[titled:], comma


def _parse(text):
    """{nom: valeurs}, et le nombre de cases non numériques par colonne, et les durées incomplètes (« 120+ » : marchait encore à 120). Séparateur et virgule décimale sont devinés."""
    names, rows, comma = _grid(text)
    columns, lost, late = {}, {}, {}
    for j, name in enumerate(names):
        cells = [r[j] for r in rows if j < len(r) and r[j].strip()]
        values = [x for c in cells if (x := _number(c, comma)) is not None]
        if len(values) >= 2 and len(values) >= len(cells) / 2:
            columns[name], lost[name] = values, len(cells) - len(values)
            late[name] = [c.strip().endswith("+") for c in cells if _number(c, comma) is not None]
    if not columns:
        raise ValueError("Aucune colonne de nombres trouvée dans ce fichier.")
    return columns, lost, late


def _short(x):
    return float(f"{x:.5g}")


def _candidates(x, whole):
    """(type de bloc, réglages, loi de scipy) pour chaque loi possible avec ces valeurs."""
    lo, hi, mean, var = float(x.min()), float(x.max()), float(x.mean()), float(x.var())
    if whole:
        if lo >= 0 and hi <= 1:
            yield "bernoulli", {"p": _short(mean)}, stats.bernoulli(mean)
            return
        if lo >= 1 and hi <= 10000:
            yield "die", {"sides": int(hi)}, stats.randint(1, int(hi) + 1)
        if lo >= 0 and 0 < mean <= 10000:
            yield "poisson", {"lam": _short(mean)}, stats.poisson(mean)
            if var < mean:
                n = min(10000, max(int(hi), round(mean ** 2 / (mean - var))))
                p = mean / n
                yield "binomial", {"n": n, "p": _short(p)}, stats.binom(n, p)
    sd = math.sqrt(var)
    yield "normal", {"mu": _short(mean), "sigma": _short(sd)}, stats.norm(mean, sd)
    if whole:
        return
    few = x if len(x) <= 5000 else np.random.default_rng(0).choice(x, 5000, replace=False)     # l'ajustement de Student est lent
    if ((x - mean) ** 4).mean() / var ** 2 > 3.3:         # queues plus lourdes que la normale
        df, loc, scale = stats.t.fit(few)
        if .2 <= df <= 200:
            yield "student", {"df": _short(df), "loc": _short(loc), "scale": _short(scale)}, stats.t(df, loc, scale)
    yield "uniform", {"a": _short(lo), "b": _short(hi)}, stats.uniform(lo, hi - lo)
    if ((x - mean) ** 3).mean() / sd ** 3 > .2:            # un maximum d'année penche vers les grandes valeurs
        for c, loc, scale in (stats.genextreme.fit(few), (0.0, *stats.gumbel_r.fit(few))):
            if -1.5 < c < 1 and scale > 0:
                yield "extreme", {"loc": _short(loc), "scale": _short(scale), "shape": _short(-c) + 0.0}, stats.genextreme(c, loc, scale)
    if lo > 0:
        yield "exponential", {"mean": _short(mean)}, stats.expon(0, mean)
        logs = np.log(x)
        if 0 < logs.std() <= 5:
            yield "lognormal", {"mu": _short(logs.mean()), "sigma": _short(logs.std())}, stats.lognorm(logs.std(), 0, math.exp(logs.mean()))
        a, _, scale = stats.gamma.fit(x, floc=0)
        if a >= 0.05:
            yield "gamma", {"shape": _short(a), "scale": _short(scale)}, stats.gamma(a, 0, scale)
        k, _, scale = stats.weibull_min.fit(few, floc=0)
        if k >= 0.1:
            yield "weibull", {"shape": _short(k), "scale": _short(scale)}, stats.weibull_min(k, 0, scale)
        power = float((x ** 2).mean())
        yield "rayleigh", {"power": _short(power)}, stats.rayleigh(0, math.sqrt(power / 2))
        if hi < 1:
            a, b, *_ = stats.beta.fit(x, floc=0, fscale=1)
            if min(a, b) >= 0.05:
                yield "beta", {"a": _short(a), "b": _short(b)}, stats.beta(a, b)


def _gap(x, law):
    """Plus grand écart entre le cumul des mesures et celui de la loi (distance de Kolmogorov)."""
    v, counts = np.unique(x, return_counts=True)
    after = np.cumsum(counts) / len(x)
    before = np.concatenate([[0], after[:-1]])
    left = law.cdf(v) if not hasattr(law.dist, "pmf") else law.cdf(v - 1e-9)
    return float(max(np.abs(law.cdf(v) - after).max(), np.abs(left - before).max()))


def _durations(x, late):
    """Durées dont certaines ne sont que des minimums : chaque loi compte la chance d'avoir tenu au moins jusque-là."""
    from .trials import censored_fits, survivors
    if (x <= 0).any():
        raise ValueError("Une durée doit être positive.")
    t, alive = survivors(x, late)
    top = float(x.max())
    edges = np.linspace(0, top, int(np.clip(1.5 * math.sqrt((~late).sum()) + 3, 6, 40)) + 1)
    before = np.concatenate([[1.0], alive])
    mass = -np.diff(before[np.searchsorted(t, edges, side="right")])
    width, line, out = float(edges[1]), np.linspace(top / 400, top, 200), []
    for kind, params, law, _ in censored_fits(x, late):
        gap = np.maximum(np.abs(1 - alive - law.cdf(t)), np.abs(1 - before[:-1] - law.cdf(t))).max()
        out.append({"type": kind, "params": {k: _short(v) for k, v in params.items()}, "gap": float(gap), "curve": {"x": line.tolist(), "y": law.pdf(line).tolist()}})
    return {"n": len(x), "late": int(late.sum()), "mean": float(x.mean()), "std": float(x.std(ddof=1)), "fits": out, "chance": 1.36 / math.sqrt((~late).sum()),
            "hist": {"x": ((edges[:-1] + edges[1:]) / 2).tolist(), "y": (mass / width).tolist(), "width": width}}


def fit(text, column=None):
    columns, lost, late = _parse(str(text))
    name = column if column in columns else next(iter(columns))
    x = np.array(columns[name], float)
    if len(x) > MAX_VALUES:
        raise ValueError(f"Au plus {MAX_VALUES} mesures par colonne (reçu : {len(x)}).")
    if len(x) < 5:
        raise ValueError(f"« {name} » n'a que {len(x)} mesures : il en faut au moins 5.")
    if any(late[name]):
        return {"columns": list(columns), "column": name, "lost": lost[name], **_durations(x, np.array(late[name]))}
    distinct, counts = np.unique(x, return_counts=True)
    whole = bool((x == np.round(x)).all()) and abs(x).max() < 1e9
    out = {"columns": list(columns), "column": name, "n": len(x), "lost": lost[name], "mean": float(x.mean()), "std": float(x.std(ddof=1)), "fits": []}
    # Des entiers peu nombreux : un bâton par valeur. Sinon un histogramme, en densité.
    if whole and distinct[-1] - distinct[0] <= 60:
        xs = np.arange(distinct[0], distinct[-1] + 1)
        ys, width = np.array([(x == v).mean() for v in xs]), 1.0
    else:
        ys, edges = np.histogram(x, bins=int(np.clip(np.histogram_bin_edges(x, "fd").size - 1, 8, 60)) if len(distinct) > 1 else 1, density=True)
        xs, width = (edges[:-1] + edges[1:]) / 2, float(edges[1] - edges[0])
    out["hist"] = {"x": xs.tolist(), "y": ys.tolist(), "width": width}
    if len(distinct) <= MAX_TABLE:
        out["table"] = ", ".join(f"{v:.10g}:{c}" for v, c in zip(distinct, counts))
    else:
        out["table"] = ", ".join(f"{v:.6g}" for v in np.quantile(x, (np.arange(SUMMARY) + .5) / SUMMARY))
        out["summary"] = SUMMARY
    if len(distinct) == 1:
        out["fits"] = [{"type": "constant", "params": {"value": float(distinct[0])}, "gap": 0.0, "curve": None}]
        return out
    line = xs if whole and width == 1.0 else np.linspace(xs[0] - width / 2, xs[-1] + width / 2, 200)
    ranked = []
    for kind, params, law in _candidates(x, whole):
        density = law.pmf if hasattr(law.dist, "pmf") else law.pdf
        with np.errstate(divide="ignore"):
            aic = 2 * len(params) - 2 * float(np.log(density(x)).sum())
        if not math.isfinite(aic):
            continue
        at = np.round(line) if hasattr(law.dist, "pmf") else line
        ranked.append((aic, {"type": kind, "params": params, "gap": _gap(x, law), "curve": {"x": at.tolist(), "y": density(at).tolist()}}))
    out["fits"] = [f for _, f in sorted(ranked, key=lambda r: r[0])]
    # Écart que le hasard seul dépasse rarement (5 % des cas) avec autant de mesures.
    out["chance"] = 1.36 / math.sqrt(len(x))
    return out
