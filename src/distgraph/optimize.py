"""Le meilleur réglage : le moins cher, ou le plus performant, qui garde une contrainte.

Une grille, puis des grilles de plus en plus serrées autour du meilleur point permis. Toutes les simulations partent de la même
graine : deux réglages sont comparés avec les mêmes tirages, donc leur différence n'est presque pas brouillée par le hasard.
"""
from __future__ import annotations

import itertools
import math
import time

from .engine import evaluate
from .knobs import read, real_number, statistic, turned
from .variables import parse

DRAWS = 20_000
BUDGET = 15             # secondes
GRID = {1: 33, 2: 11, 3: 6}


def optimize(graph, knobs, goal, limit=None, budget=BUDGET):
    """knobs : [{"name", "from", "to"}]. goal : {"text"} (formule des variables) ou {"node", "stat", "at"}, et "sense" ("min" ou "max").
    limit : {"node", "stat", "at", "op" ("<=" ou ">="), "value"}."""
    if not 1 <= len(knobs) <= 3:
        raise ValueError("Choisis de 1 à 3 réglages à chercher.")
    names = [k["name"] for k in knobs]
    if len(set(names)) < len(names):
        raise ValueError("Le même réglage est choisi deux fois.")
    start, whole, lo, hi = [], [], [], []
    for k in knobs:
        v, w = read(graph, k["name"])
        a, b = float(k["from"]), float(k["to"])
        if not (math.isfinite(a) and math.isfinite(b) and a < b):
            raise ValueError("Pour chaque réglage, le début doit être plus petit que la fin.")
        start.append(v), whole.append(bool(w or k.get("whole"))), lo.append(a), hi.append(b)
    sign = -1 if goal.get("sense") == "max" else 1
    end, seen, exact = time.monotonic() + budget, {}, True

    def measure(what, law):
        return statistic(law, what.get("stat", "mean"), what.get("at"))

    def at(x):
        """(coût, contrainte, permis ?) en ce point ; coût infini si le projet n'y est pas calculable."""
        nonlocal exact
        if x not in seen:
            try:
                g = turned(graph, dict(zip(names, x)))
                wanted = {w["node"]: real_number(g.variable(w["node"])) for w in (goal, limit or {}) if w.get("node")}
                laws = dict(zip(wanted, evaluate(wanted.values(), n_samples=DRAWS)))
                for law in laws.values():
                    if isinstance(law, ValueError):
                        raise law
                    exact &= law.exact
                cost = measure(goal, laws[goal["node"]]) if goal.get("node") else float(parse(str(goal["text"]), g.variables))
                level = measure(limit, laws[limit["node"]]) if limit else None
                ok = limit is None or (level <= limit["value"] if limit["op"] == "<=" else level >= limit["value"])
                seen[x] = (cost, level, ok) if math.isfinite(cost) else (math.inf, level, False)
            except (ValueError, OverflowError, ZeroDivisionError) as e:
                seen[x] = (math.inf, None, False, str(e))
        return seen[x]

    def rank(x):
        """Le meilleur point permis ; à défaut, le plus proche de la contrainte."""
        cost, level, ok = at(x)[:3]
        if ok:
            return 0, sign * cost
        return (1, abs(level - limit["value"])) if level is not None and limit else (2, 0)

    def axis(i, a, b, n):
        if whole[i]:
            a, b = math.ceil(a), math.floor(b)
            return sorted({round(a + (b - a) * k / (n - 1)) for k in range(n)}) if b > a else [a]
        if a > 0 and b / a > 30:
            return [float(f"{a * (b / a) ** (k / (n - 1)):.12g}") for k in range(n)]
        return [float(f"{a + (b - a) * k / (n - 1):.12g}") for k in range(n)]

    n, d = GRID[len(knobs)], len(knobs)
    here = tuple(round(v) if w else v for v, w in zip(start, whole))
    points = [here] if all(a <= v <= b for v, a, b in zip(here, lo, hi)) else []
    box, late, rounds = list(zip(lo, hi)), False, 0
    best = None
    while rounds < 18 and not late:
        grid = [axis(i, *box[i], n if not rounds else (9, 7, 5)[d - 1]) for i in range(d)]
        for x in [*points, *itertools.product(*grid)]:
            at(x)
            if time.monotonic() > end:
                late = True
                break
        points = []
        before, best = best, min(seen, key=rank)
        if all(b - a <= (.5 if w else 1e-5 * max(abs(x), 1e-9)) for (a, b), w, x in zip(box, whole, best)):
            break
        # La prochaine grille va un peu au-delà des voisins : le meilleur point glisse le long de la contrainte.
        new = []
        for i, (a, b) in enumerate(box):
            g, x = grid[i], best[i]
            below, above = [v for v in g if v < x], [v for v in g if v > x]
            left, right = x - below[-1] if below else (b - a) / 4, above[0] - x if above else (b - a) / 4
            new.append((max(lo[i], x - 1.4 * left), min(hi[i], x + 1.4 * right)))
        box, rounds = new, rounds + 1
    if rank(best)[0] == 2:
        raise ValueError(next((v[3] for v in seen.values() if len(v) > 3), "Le projet n'est calculable nulle part dans ces limites."))
    cost, level, ok = at(best)[:3]
    out = {"values": dict(zip(names, best)), "cost": cost, "level": level, "ok": ok, "exact": exact, "tried": len(seen), "late": late,
           "edge": [k for k, x, a, b in zip(names, best, lo, hi) if x in (a, b)]}
    if d == 1:
        rows = sorted((x[0], v[0], v[1]) for x, v in seen.items() if math.isfinite(v[0]))
        out["curve"] = {"x": [r[0] for r in rows], "cost": [r[1] for r in rows], "level": [r[2] for r in rows] if limit else None}
    return out
