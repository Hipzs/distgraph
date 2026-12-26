"""Un résultat selon une variable : ce que trace le bloc « Courbe de réponse ».

L'interface demande des points par petits paquets. Chaque appel rend ce qu'il a eu le temps de calculer,
pour que la courbe se dessine au fur et à mesure et que le reste du projet garde la main.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .engine import evaluate

BUDGET = 0.3            # secondes par appel, au moins un point
DRAWS = 40_000


def _finite(x):
    return float(x) if x is not None and math.isfinite(x) else None


def _read(rv, law, more=False):
    if isinstance(law, ValueError):
        return {"error": str(law)}
    if rv.dim or rv.is_complex:
        return {"error": "Prends un élément du vecteur, ou résume-le." if rv.dim else "Prends d'abord le module, ou une des deux parties."}
    out = {"exact": law.exact, "mean": _finite(law.mean), "std": _finite(law.std), "median": _finite(law.quantile(np.array(0.5)))}
    if more:                # scénarios : l'intervalle qui contient 9 cas sur 10
        out["low"], out["high"] = (_finite(v) for v in law.quantile(np.array([.05, .95])))
    if rv.op in ("versus", "metric"):           # un nombre : ni écart-type ni médiane, mais une erreur propre au test simulé
        out["err"] = rv.detail[1].get("stderr") or 0.0
    elif not law.exact:
        out["err"] = _finite(law.error)
    return out


def sweep(graph, nodes, points, budget=BUDGET, more=False):
    """`points` : une liste de {variable: valeur}. Rend, pour les premiers d'entre eux, {bloc: résultat} ; les autres restent à demander."""
    end, out = time.monotonic() + budget, []
    names = {str(v["name"]) for v in graph.data.get("variables", [])}
    for values in points:
        if unknown := set(values) - names:
            raise ValueError(f"Variable inconnue : « {unknown.pop()} ».")
        try:
            g = type(graph)({**graph.data, "variables": [{**v, "value": values.get(v["name"], v.get("value", 0))} for v in graph.data["variables"]]})
        except ValueError as e:
            out.append({i: {"error": str(e)} for i in nodes})
            continue
        built, row = {}, {}
        for i in nodes:
            try:
                built[i] = g.variable(i)
            except ValueError as e:
                row[i] = {"error": str(e)}
        for (i, rv), law in zip(built.items(), evaluate(built.values(), n_samples=DRAWS)):
            row[i] = _read(rv, law, more)
        out.append(row)
        if time.monotonic() > end:
            break
    return out
