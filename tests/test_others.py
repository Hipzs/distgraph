"""X sachant une condition posée sur un autre bloc : la moyenne et P(condition) écrites avec les variables."""
import math

import pytest

from distgraph.graph import Graph

VALUES = dict(m=10, d=2, k=11, q=13, n=5, p=.3, a=4, b=6)
E, G, P = lambda s: ("exponential", {"mean": s}), lambda s, t: ("gamma", {"shape": s, "scale": t}), lambda s: ("poisson", {"lam": s})
B, N, U = lambda n, p: ("binomial", {"n": n, "p": p}), lambda a, b: ("normal", {"mu": a, "sigma": b}), lambda a, b: ("uniform", {"a": a, "b": b})


def given(laws, op=">", link="add", kept="x", on="s", params=None, **values):
    """Résultat de « kept sachant on op k », où s combine les blocs x, y, z."""
    values = {**VALUES, **values}
    nodes = [{"id": i, "type": t, "name": i.upper(), "params": p} for i, (t, p) in zip("xyz", laws)]
    if link == "compare":
        nodes += [{"id": "s", "type": "compare", "name": "C", "params": {"op": op}}, {"id": "g", "type": "given", "name": "g", "params": {}}]
    else:
        nodes += [{"id": "s", "type": link, "name": "Total", "params": params or {}},
                  {"id": "g", "type": "conditional", "name": "g", "params": {"op": op, "value": "k", "high": "q"}}]
    edges = [{"from": i, "to": "s", "port": 0 if link in ("add", "affine") else j} for j, i in enumerate("xyz"[:len(laws)])]
    edges += [{"from": kept, "to": "g", "port": 0}, {"from": on, "to": "g", "port": 1}]
    return Graph({"nodes": nodes, "edges": edges, "variables": [{"name": a, "value": v} for a, v in values.items()]}).summaries()["g"]


def right(r):
    """La formule existe, et donne la moyenne calculée par ailleurs."""
    assert r.get("expected"), r
    assert math.isclose(r["expected"]["value"], r["mean"], rel_tol=1e-6)
    return r["expected"]["tex"]


def steps(r):
    return " ".join(line for s in r["method"] for line in s["lines"])


@pytest.mark.parametrize("op", [">", "<=", "in", "out"])
@pytest.mark.parametrize("laws, link, values", [
    ([E("m"), E("m")], "add", {}), ([E("a"), E("b")], "add", {}), ([G("a", "m"), G("b", "m")], "add", dict(k=80, q=120)),
    ([P("a"), P("b")], "add", {}), ([B("n", "p"), B(8, "p")], "add", dict(k=4, q=6)), ([N("m", "d"), N("b", "d")], "add", dict(k=15, q=18)),
    ([E("a"), E("b")], "sub", dict(k=1, q=3)), ([E("a"), E("b")], "sub", dict(k=-2, q=3)), ([E("a"), E("b")], "sub", dict(k=-5, q=-2))])
def test_the_mean_given_a_total_or_a_gap(laws, link, values, op):
    r = given(laws, op, link, **values)
    formula, lines = right(r), r["literal"]["lines"]
    assert any(line.startswith("P(") and " = " in line and "Total" in line for line in lines)
    if "W(" in formula:          # la fonction nommée est définie
        assert any(line.startswith("W(t) = ") for line in lines) and "W(t) = " in steps(r)


@pytest.mark.parametrize("laws, op, formula", [
    ([E("a"), E("b")], ">", r"\frac{a \left(a + 2 b\right)}{a + b}"), ([E("a"), E("b")], "<", r"\frac{a b}{a + b}"),
    ([N("m", "d"), N("k", "d")], ">", r"\varphi\left(\frac{k - m}{\sqrt{2} d}\right)")])
def test_the_mean_given_that_x_wins(laws, op, formula):
    assert formula in right(given(laws, op, "compare"))


def test_what_the_condition_does_not_touch_keeps_its_mean():
    assert right(given([E("a"), E("b")], kept="s", on="x", k=3)) == "a + b + k"
    assert right(given([E("a"), N("b", "d")], kept="s", on="x", k=3)) == "a + b + k"
    assert r"P(\text{X} \ge k)" in right(given([P("a"), P("b")], kept="s", on="x", k=3))


def test_a_condition_on_a_line_of_x():
    assert right(given([E("m")], link="affine", params={"a": "d", "b": "b"}, k=30)) == r"\frac{- b + d m + k}{d}"
    right(given([E("m")], link="affine", params={"a": "-d", "b": "b"}, k=-9))


def test_the_chance_of_the_condition_for_one_value_of_x():
    r = steps(given([E("a"), E("b")]))
    assert r"\mid X=x) = e^{\frac{- k + x}{b}}" in r and "ramené à" in r
    assert r"\mid X=x) = 1-e^{- \frac{x}{b}}" in steps(given([N("a", "d"), E("b")], ">", "compare"))
    assert r"\mid X=x) = 1-\sum_{i=0}^{k - x}" in steps(given([P("a"), P("b")]))


def test_no_formula_rather_than_a_wrong_one():
    for laws in ([U(0, "m"), U(0, "m")], [N("m", "d"), E("b")], [P("a"), ("die", {})]):
        r = given(laws, k=6)
        assert not (r.get("expected") or {}).get("tex") and r["exact"]
