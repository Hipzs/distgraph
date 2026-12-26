"""Discret, continu, ou les deux : ce que disent la forme et le nom des ports.

« point » : un seul nombre possible. « mixed » : une part continue, plus des valeurs précises de probabilité non nulle,
comme max(X, 0). Le dessin d'une loi ne suffit pas : une loi discrète de mille valeurs ressemble à une courbe.
"""
from __future__ import annotations

import numpy as np

from .laws import Circle, ComplexSamples, Continuous, Discrete, IidVector, Samples

FIXED = ("point", "discrete")
STEPS = ("floor", "ceil", "round")


def _of_law(law):
    """D'après une loi exacte seule : None si elle ne tranche pas."""
    if isinstance(law, IidVector):
        law = law.component
    if isinstance(law, Discrete):
        return "point" if law.is_point else "discrete"
    if isinstance(law, Circle):
        return "discrete" if law.phases else "continuous"
    return None


class Nature:
    def __init__(self, solver):
        self.solver, self.memo = solver, {}

    def __call__(self, node, law=None):
        """`law` : la loi déjà calculée, exacte ou simulée, si on l'a."""
        out = self._node(node)
        if isinstance(law, (Samples, ComplexSamples)) and out not in FIXED:
            # Deux tirages continus ne sont jamais égaux : toute répétition trahit une masse ponctuelle.
            _, counts = np.unique(law.samples, return_counts=True)
            again = counts[counts > 1].sum() / counts.sum()
            return "discrete" if again > .999 else "mixed" if again > .001 else "continuous"
        return out

    def _node(self, node):
        if node not in self.memo:
            law = self._law(node)
            self.memo[node] = _of_law(law) or self._combined(node)
        return self.memo[node]

    def _law(self, node):
        from .engine import NotExact
        try:
            return self.solver.law(node)
        except (NotExact, ValueError):
            return None

    def _may_vanish(self, node):
        """Cette entrée vaut-elle zéro avec une probabilité non nulle ?"""
        law = self._law(node)
        if isinstance(law, Discrete):
            return bool((law.values == 0).any())
        if isinstance(law, Continuous):
            return float(law.cdf(0.0) - law.cdf(-1e-9)) > 1e-6
        return not (isinstance(law, Circle) or self._node(node) == "continuous")

    def _combined(self, node):
        op = node.op
        if op in ("threshold", "versus", "metric"):
            return "point"
        if op in ("gt", "ge", "eq", "detect") or op == "apply" and node.params["f"] in STEPS:
            return "discrete"
        if op == "convert":
            if node.params["bits"] or self._node(node.inputs[0]) in FIXED:
                return "discrete"
            return "continuous" if isinstance(self._law(node), Continuous) else "mixed"
        if op == "source":
            return "continuous"
        if op == "made":
            return node.params["spec"].nature
        if op == "component" and node.inputs[0].op == "made":
            return node.inputs[0].params["spec"].nature
        if op == "map":
            return "discrete" if self._node(node.inputs[0]) in FIXED else "continuous"
        if op == "compound":
            return "discrete" if self._node(node.inputs[1]) in FIXED else "mixed" if self._may_vanish(node.inputs[0]) else "continuous"
        kinds = [self._node(i) for i in (node.inputs[1:] if op == "where" else node.inputs[:1] if op == "given" else node.inputs)]
        if all(k in FIXED for k in kinds) and not (op == "stack" and set(kinds) == {"point"}):
            return "discrete"
        if op == "stack":
            return kinds[0] if len(set(kinds)) == 1 else "mixed"
        moving = [k for k in kinds if k != "point"]
        if op in ("add", "sub"):            # une seule part continue lisse toute la somme
            return "continuous" if "continuous" in kinds else "mixed"
        if op in ("mul", "div"):
            top = node.inputs if op == "mul" else node.inputs[:1]
            if "continuous" in kinds:
                return "mixed" if any(self._may_vanish(i) for i in top) else "continuous"
            return "mixed"
        if op in ("kth", "where"):
            return "continuous" if set(kinds) == {"continuous"} else "mixed"
        return moving[0]
