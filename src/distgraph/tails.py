"""Une moyenne ou un écart-type existent-ils ? On suit le poids des queues, bloc après bloc.

Queue d'indice a : P(X > x) décroît comme x^(-a). La moyenne existe si a > 1, l'écart-type si a > 2. `inf` : queue légère.
En cas de doute (entrées qui partagent un tirage et peuvent se compenser), on répond `inf` : pas d'alerte à tort.
"""
from __future__ import annotations

from math import inf

import numpy as np

from .engine import NotExact, _reaches
from .laws import Continuous, Discrete, Law, Samples


class Tails:
    def __init__(self, solver):
        self.solver, self.memo = solver, {}

    def missing(self, node):
        """(pas de moyenne, pas d'écart-type)"""
        a = min(self(node))
        return a <= 1.05, a <= 2.05

    def __call__(self, node):
        """(indice à droite, indice à gauche)"""
        if node not in self.memo:
            self.memo[node] = inf, inf          # un nœud qui se lit lui-même : sans avis
            if not node.is_complex:
                self.memo[node] = self._of(node)
        return self.memo[node]

    def _law(self, node):
        try:
            law = self.solver.law(node)
        except (NotExact, ValueError):
            law = node._law
        return law if isinstance(law, Law) else None

    def _free(self, *nodes):
        """Vrai si ces entrées ne partagent aucun tirage."""
        seen = set()
        for n in nodes:
            mine = _reaches(n, {})[0]
            if seen & mine:
                return False
            seen |= mine
        return True

    def _source(self, node):
        law = node.params.get("law")
        name, params = getattr(law, "family", None) or ("", ())
        if name == "student":
            return params[0], params[0]
        if not isinstance(law, Continuous):
            return inf, inf
        with np.errstate(all="ignore"):
            a = inf if np.isfinite(law.std) else 1.5 if np.isfinite(law.mean) else 1.0
        return a if law.hi == np.inf else inf, a if law.lo == -np.inf else inf

    def _near_zero(self, node):
        """Indice de 1/X : comment P(|X| < e) tend vers 0."""
        law = self._law(node)
        if law is None or isinstance(law, Discrete) or not hasattr(law, "cdf"):
            return inf
        a, b = law.quantile(np.array([.25, .75]))
        size, few = max(abs(a), abs(b)), isinstance(law, Samples)
        e = size * (.02 if few else 1e-3)
        m = [float(law.cdf(t) - law.cdf(-t)) for t in (e, 2 * e)]
        if m[0] < (3e-4 if few else 1e-12):
            return inf
        k = float(np.log2(m[1] / m[0]))
        return float(round(k)) if abs(k - round(k)) < (.2 if few else .03) else k

    def _number(self, node):
        law = self._law(node)
        return law if isinstance(law, Discrete) and law.is_point else None

    def _positive(self, node):
        law = self._law(node)
        return isinstance(law, (Continuous, Samples)) and (law.lo if isinstance(law, Continuous) else law.samples[0]) >= 0 or isinstance(law, Discrete) and law.values[0] >= 0

    def _power(self, n):
        """(X, p) si le nœud vaut X puissance p."""
        if n.op == "apply" and n.params["f"] in ("square", "sqrt"):
            x, p = self._power(n.inputs[0])
            return x, p * (2 if n.params["f"] == "square" else .5)
        if n.op == "apply" and n.params["f"] == "exp" and n.inputs[0].op == "mul" and len(n.inputs[0].inputs) == 2:         # exp(p·ln X)
            for a, b in (n.inputs[0].inputs, n.inputs[0].inputs[::-1]):
                if a.op == "apply" and a.params["f"] == "log" and (c := self._number(b)) is not None and c.values[0] > 0:
                    return a.inputs[0], float(c.values[0])
        if n.op == "mul":
            parts = [self._power(x) for x in n.inputs]
            if len({x for x, _ in parts}) == 1:
                return parts[0][0], sum(p for _, p in parts)
        return n, 1.0

    def _of(self, n):
        op, xs = n.op, n.inputs
        if op in ("mul", "apply") and not n.dim:
            x, p = self._power(n)
            if x is not n:
                r, l = self(x)
                return (r / p, l / p) if p % 2 == 1 else (min(r, l) / p, inf)
            if op == "apply" and n.params["f"] == "exp" and getattr(self._law(xs[0]), "gamma", None):
                return 1 / self._law(xs[0]).gamma[1], inf          # exp d'une exponentielle : loi de Pareto
        if op == "source":
            return self._source(n)
        if n.dim and op != "stack":
            return (inf, inf) if op != "made" else self._all(xs)
        t = [self(x) for x in xs]
        if op in ("add", "sub"):
            if op == "sub":
                t[1] = t[1][::-1]
            right, left = [i for i, a in enumerate(t) if a[0] < inf], [i for i, a in enumerate(t) if a[1] < inf]
            if any(i != j for i in right for j in left) and not self._free(*xs):
                return inf, inf          # les deux queues peuvent se compenser
            return min(a for a, _ in t), min(b for _, b in t)
        if op in ("mul", "div"):
            if op == "div":
                if not self._free(*xs):
                    return inf, inf
                t[1] = (self._near_zero(xs[1]),) * 2 if self._number(xs[1]) is None else (inf, inf)
            factors = [self._number(x) for x in xs]
            if any(c is not None and c.values[0] == 0 for c in factors):
                return inf, inf
            moving = [i for i, c in enumerate(factors) if c is None]
            if len(moving) == 1 and (op == "mul" or moving == [0]):
                turned = sum(c.values[0] < 0 for c in factors if c is not None) % 2
                return t[moving[0]][::-1] if turned else t[moving[0]]
            if not self._free(*xs):
                return inf, inf
            a = min(min(p) for p in t)
            return a, inf if all(map(self._positive, xs)) else a
        if op == "apply":
            (r, l), f = t[0], n.params["f"]
            return (min(r, l), inf) if f == "abs" else (inf, inf)
        if op in ("repeat", "reduce"):
            if op == "reduce" and (xs[0].op != "stack" and not self.solver.iid(xs[0])):
                return inf, inf
            many = xs[0].inputs if op == "reduce" and xs[0].op == "stack" else None
            size = len(many) if many else xs[0].dim if op == "reduce" else n.params["n"]
            sides = [self(x) for x in many] if many else [t[0] if op == "repeat" else self(xs[0][0])] * size
            if many and not self._free(*many):
                return inf, inf
            return self._ranked(n.params["agg"], n.params.get("k") or 1, sides)
        if op == "kth":
            if self._free(*xs):
                return self._ranked("kth_largest", n.params["k"], t)
            return min(a for a, _ in t) if n.params["k"] == 1 else inf, min(b for _, b in t) if n.params["k"] == len(xs) else inf
        if op == "where" and self._free(*xs):
            return min(t[1][0], t[2][0]), min(t[1][1], t[2][1])
        if op == "given" and self._free(*xs):
            return t[0]
        if op == "compound":          # somme d'un nombre aléatoire de montants : la queue d'un seul montant
            return t[1]
        if op == "component":
            return self(xs[0].inputs[n.params["i"]]) if xs[0].op in ("stack", "made") and len(xs[0].inputs) > n.params["i"] else (inf, inf)
        return inf, inf

    def _all(self, xs):
        t = [self(x) for x in xs]
        return min((a for a, _ in t), default=inf), min((b for _, b in t), default=inf)

    @staticmethod
    def _ranked(agg, k, sides):
        """Résumé de tirages indépendants. Le k-ième plus grand dépasse x si k valeurs le dépassent."""
        size, right, left = len(sides), sorted(a for a, _ in sides), sorted(b for _, b in sides)
        kth = lambda j: (sum(right[:j]), sum(left[:size - j + 1]))         # j-ième plus grand
        if agg in ("sum", "mean"):
            return right[0], left[0]
        if agg in ("max", "kth_largest"):
            return kth(1 if agg == "max" else min(k, size))
        if agg in ("min", "kth_smallest"):
            return kth(size if agg == "min" else max(size - k + 1, 1))
        if agg == "sum_top":
            return right[0], kth(min(k, size))[1]
        if agg == "sum_bottom":
            return kth(max(size - k + 1, 1))[0], left[0]
        return inf, inf
