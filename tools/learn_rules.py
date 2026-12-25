"""Prépare les règles livrées avec distgraph : python tools/learn_rules.py

SymPy cherche la répartition de chaque forme courante, une simulation la vérifie, puis tout est
écrit dans src/distgraph/regles.json. À relancer si derivation.py ou rules.py changent de format.
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from distgraph import rules  # noqa: E402
from distgraph.derivation import NoDerivation, rule_for  # noqa: E402

ORDER = ["U", "G3", "G2", "G1", "-G3", "-G2", "-G1"]
PAIRS = [" ".join(c) for c in itertools.combinations_with_replacement(ORDER, 2)]
TRIPLES = [" ".join(c) for c in itertools.combinations_with_replacement(["U", "G1", "-G1"], 3)]
PRODUCTS = ["U0b*U0b", "U0b*Uab", "Uab*Uab", "U0b*U0b*U0b"]


def examples(key, rng):
    """Valeurs variées : largeurs toutes différentes, ou égales entre elles."""
    parts = key.split("*" if "*" in key else " ")
    for k in range(60):
        values = rng.uniform(0.5, 5, len(parts))
        if "*" in key:
            pairs = sorted(([v * rng.uniform(0.1, 0.9), v] if p == "Uab" else [v] for p, v in zip(parts, values)), key=lambda q: -q[-1])
            free, both = [q for q in pairs if len(q) == 1], [q for q in pairs if len(q) == 2]
            if k % 3 == 0:
                both = both[:1] * len(both)
            yield [float(v) for q in free + both for v in q]
            continue
        n = parts.count("U")
        widths = np.sort(values[:n])[::-1]
        if n and k % 5 == 1:
            widths[:] = widths[0]
        if k % 5 == 2 and n > 2:
            widths[1] = widths[0]
        if k % 5 == 3 and n > 2:
            widths[2] = widths[1]
        if k % 5 == 4 and n > 2:
            widths[0] = widths[1] + widths[2]
        rest = [v for _, group in itertools.groupby(zip(parts[n:], values[n:]), key=lambda g: g[0]) for v in sorted((g[1] for g in group), reverse=True)]
        yield [float(v) for v in [*widths, *rest]]


def study(key, cases=None):
    found = []
    for values in cases or examples(key, np.random.default_rng(3)):
        if any(rules.holds(r, dict(zip(rules.LETTERS, values))) for r in found):
            continue
        try:
            rule = rule_for(key, values, seconds=60)
        except NoDerivation as e:
            return found, f"{key} {np.round(values, 2)} : {e}"
        if not rules.verified(rule, values):
            return found, f"{key} {np.round(values, 2)} : non vérifiée"
        found.append(rule)
    return found, ""


if __name__ == "__main__":
    jobs = [(k, None) for k in PAIRS + TRIPLES + PRODUCTS] + [("U U U U", [[1.0] * 4])]
    out = {}
    with ProcessPoolExecutor() as pool:
        futures = {pool.submit(study, *j): j[0] for j in jobs}
        for f in as_completed(futures):
            out[futures[f]], trouble = f.result()
            if trouble:
                print("Sans règle :", trouble, flush=True)
    found = [r for k, _ in jobs for r in out[k]]
    # Les règles apprises en se servant de l'application, puis poussées, sont gardées.
    keys = {k for k, _ in jobs}
    found += [r for r in rules._read(rules.SHIPPED) if r["key"] not in keys]
    rules.write(rules.SHIPPED, found)
    print(f"{len(found)} règles, {rules.SHIPPED.stat().st_size // 1000} ko")
