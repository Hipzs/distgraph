"""Chaque fonction citée dans une formule est expliquée, et F_i renvoie à la bonne entrée."""
import pytest

from distgraph.glossary import glossary
from distgraph.graph import Graph


def words(nodes, wires, last, **variables):
    nodes = [{"id": i, "type": t, "name": f"Bloc {i}", "params": p} for i, t, p in nodes]
    edges = [{"from": w[0], "to": w[1], "port": int(w[2:] or 0)} for w in wires.split()]
    r = Graph({"nodes": nodes, "edges": edges, "variables": [{"name": k, "value": v} for k, v in variables.items()]}).summaries()[last]
    return {g["name"]: g for g in r["glossary"]}


def test_each_input_of_a_maximum():
    g = words([("a", "exponential", {"mean": "m"}), ("b", "normal", {"mu": 1, "sigma": 2}), ("c", "die", {}), ("k", "max", {})], "ak bk", "k", m=3)
    each = g["F_{i}"]
    assert "1 : « Bloc a » ; 2 : « Bloc b »" in each["text"] and each["tex"][0] == r"F_{i}(x) = P(X_{i} \le x)"
    assert r"F_{1}(x) = 1-e^{- \frac{x}{m}}" in each["tex"] and any(t.startswith(r"F_{2}(x) = \Phi") for t in each["tex"])
    assert r"\Phi" in g and r"\varphi" in g          # citée seulement par la formule d'une entrée


def test_an_input_computed_from_others_is_not_given_the_formula_of_one_of_them():
    g = words([("a", "exponential", {"mean": 2}), ("b", "normal", {}), ("s", "add", {}), ("t", "threshold", {"p": .1})], "as bs st", "t")
    assert "Pas de formule courte pour « Bloc s »" in g["F_{X}"]["text"] and not any("frac" in t for t in g["F_{X}"]["tex"])


def test_the_side_of_a_comparison():
    g = words([("a", "normal", {"mu": 5}), ("c", "compare", {"op": "<", "value": 3})], "ac", "c")
    assert "« Bloc a »" in g["F_{A}"]["text"]


@pytest.mark.parametrize("line, name", [
    (r"f(x) = \varphi\left(x\right)", r"\varphi"), (r"s = \Phi^{-1}\left(0{,}9\right)", r"\Phi^{-1}"), (r"E[X] = \Gamma\left(1+\frac{1}{k}\right)", r"\Gamma"),
    (r"F(x) = 1-Q_{1}\left(2,\, x\right)", "Q_{1}"), (r"f(x) = I_{0}\left(2 x\right)", "I_{0}"), (r"P(X=x) = \binom{5}{x}", r"\binom{n}{k}"), (r"E[Y] = \frac{10 \gamma}{\ln 10}", r"\gamma")])
def test_known_functions(line, name):
    from distgraph import normal
    from distgraph.engine import ExactSolver
    assert name in [g["name"] for g in glossary(normal(0, 1), ExactSolver(), [line])]
