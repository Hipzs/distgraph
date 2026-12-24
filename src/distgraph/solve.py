"""Quelle valeur donner à une variable pour qu'un bloc ait l'espérance voulue ?

Par exemple le SNR qui donne Pd = 0,9. La recherche part de la valeur actuelle,
encadre la cible, puis resserre l'encadrement.
"""
from __future__ import annotations

import math
import time

BUDGET = 20             # secondes
DRAWS = 100_000


class _Late(Exception):
    pass


def _candidates(v0, whole):
    """Valeurs à essayer de part et d'autre de v0 : d'abord du même signe, puis au-delà."""
    step = 1 if whole else max(abs(v0) / 4, 0.25) if v0 else 0.25
    steps = [step * 2 ** (k if whole else k / 1.5) for k in range(18)]
    up = [v0 + s for s in steps if s < 1e6 * max(1, abs(v0))]
    down = [v0 - s for s in steps if s < 1e6 * max(1, abs(v0))]
    if v0 > 0:
        near = [v0 / 2 ** k for k in range(1, 21)]
        if whole:
            near = sorted({max(1, round(x)) for x in near} - {v0}, reverse=True)
        return [(up, near), ([], [x for x in down if x < 0])]
    if v0 < 0:
        return [([v0 / 2 ** k for k in range(1, 21)], down), ([x for x in up if x > 0], [])]
    return [(up, down)]


def search(f, v0, target, budget=BUDGET):
    """f(v) -> (espérance, exact). Rend {"value", "mean", "exact", "whole", "points"}."""
    end, seen, exact = time.monotonic() + budget, {}, [True]

    def at(v):
        if v not in seen:
            if time.monotonic() > end:
                raise _Late
            try:
                m, ok = f(v)
                exact[0] &= ok
                seen[v] = float(m) if math.isfinite(m) else None
            except (ValueError, OverflowError, TypeError):       # TypeError : entier trop grand pour numpy
                seen[v] = None
        return seen[v]

    m0, exact[0] = f(v0)           # une erreur à la valeur actuelle remonte telle quelle
    if not math.isfinite(m0):
        raise ValueError("𝔼 n'est pas calculable avec la valeur actuelle.")
    seen[v0] = float(m0)
    try:
        whole = v0 == int(v0) and at(v0 + 0.5) is None and (at(v0 + 1) is not None or at(v0 - 1) is not None)
        found = _bracket(at, v0, target, whole)
        if found is None:
            values = [m for m in seen.values() if m is not None]
            lo, hi = min(values), max(values)
            if hi - lo < 1e-12 * max(1, abs(hi)):
                raise ValueError("Cette variable ne change pas 𝔼 : choisis-en une autre, ou un autre bloc.")
            raise ValueError(f"Aucune solution trouvée : 𝔼 reste entre {_fr(lo)} et {_fr(hi)} "
                             "pour toutes les valeurs essayées.")
        value = _refine(at, *found, target, whole, exact)
    except _Late:
        raise ValueError("Recherche trop longue : simplifie le projet, ou pars d'une valeur plus proche.") from None
    points = _curve(at, v0, value, whole, end) if exact[0] else []
    return {"value": value, "mean": seen[value], "exact": exact[0], "whole": whole, "points": points}


def _fr(x):
    return f"{x:.4g}".replace(".", ",")


def _bracket(at, v0, target, whole):
    if at(v0) == target:
        return v0, v0
    for sides in _candidates(v0, whole):
        last, alive = [v0, v0], [True, True]
        for k in range(max(map(len, sides))):
            for i, side in enumerate(sides):
                if k >= len(side) or not alive[i]:
                    continue
                x = side[k]
                m = at(x)
                if m is None:           # valeur interdite : on s'approche de la limite, sans la passer
                    alive[i], bad = False, x
                    for _ in range(12):
                        x = round((last[i] + bad) / 2) if whole else (last[i] + bad) / 2
                        if x in (last[i], bad):
                            break
                        m = at(x)
                        if m is None:
                            bad = x
                        elif (m - target) * (at(last[i]) - target) <= 0:
                            return last[i], x
                        else:
                            last[i] = x
                elif (m - target) * (at(last[i]) - target) <= 0:
                    return last[i], side[k]
                else:
                    last[i] = side[k]
    return None


def _refine(at, a, b, target, whole, exact):
    for _ in range(200):
        m = round((a + b) / 2) if whole else (a + b) / 2
        if m in (a, b) or not whole and abs(b - a) <= (1e-12 if exact[0] else 1e-5) * max(abs(a), abs(b)):
            break
        fm = at(m)
        if fm is None:
            raise ValueError("La recherche passe par une valeur interdite : pars d'une valeur plus proche.")
        if fm == target:
            return m
        if (fm - target) * (at(a) - target) <= 0:
            b = m
        else:
            a = m
    # Une probabilité « au moins égale » à la cible ; sans effet quand la courbe est continue.
    return max((a, b), key=lambda v: (at(v) >= target, -abs(at(v) - target)))


def _curve(at, v0, value, whole, end):
    pad = max(abs(value - v0), abs(value) / 2, 1) * 0.6
    lo, hi = min(v0, value) - pad, max(v0, value) + pad
    if v0 > 0 and value > 0 and lo <= 0:
        lo = 1 if whole else min(v0, value) / 20
    xs = [lo + (hi - lo) * k / 40 for k in range(41)]
    xs = sorted({max(1, round(x)) for x in xs} if whole else {*xs, value})
    points = []
    try:
        for x in xs:
            if time.monotonic() > end - BUDGET / 4:
                return []
            points.append((x, at(x)))
    except _Late:
        return []
    return [p for p in points if p[1] is not None]


def solve(graph, node_id, name, target, budget=BUDGET):
    from .engine import evaluate
    if name not in graph.variables:
        raise ValueError(f"Variable inconnue : « {name} ».")
    target = float(target)
    if not math.isfinite(target):
        raise ValueError("Valeur voulue : nombre attendu.")
    built = graph.variable(node_id)
    if built.is_complex or built.dim:
        raise ValueError("La recherche porte sur un nombre réel : prends un module, un élément ou un résumé.")

    def at(v):
        data = {**graph.data, "variables": [{**w, "value": v if w["name"] == name else w["value"]}
                                            for w in graph.data["variables"]]}
        return type(graph)(data)

    def f(v):
        law, = evaluate([at(v).variable(node_id)], n_samples=DRAWS)
        if isinstance(law, ValueError):
            raise law
        return law.mean, law.exact
    out = search(f, graph.variables[name], target, budget)
    out["formula"] = []
    if out["exact"] and not out["whole"]:
        from .literal import solve_formula
        out["formula"] = solve_formula(at(out["value"]).variable(node_id), name, out["value"], target)
    return out
