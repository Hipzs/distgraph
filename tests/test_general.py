"""Les lettres de l'utilisateur restent dans les formules, même quand le résultat n'a pas de nom connu."""
import numpy as np
import pytest

from distgraph.blocks import BLOCKS
from distgraph.graph import Graph

U = lambda a, b: ("uniform", {"a": a, "b": b})
E = lambda m: ("exponential", {"mean": m})
N = lambda m, s: ("normal", {"mu": m, "sigma": s})
B = lambda p: ("bernoulli", {"p": p})
VALUES = {"a": 4, "b": 6, "m": 10, "q": .3, "k": 5}


def result(sources, block, params=None, before=None, **values):
    """Résultat d'un bloc branché aux sources ; `before` : une opération entre les deux."""
    nodes, edges = [], []
    for i, (kind, p) in enumerate(sources):
        nodes.append({"id": f"s{i}", "type": kind, "name": f"S{i}", "params": p})
    wired = [f"s{i}" for i in range(len(sources))]
    for name, kind, p in ([("mid", before, {})] if before else []) + [("out", block, params or {})]:
        nodes.append({"id": name, "type": kind, "name": name, "params": p})
        edges += [{"from": w, "to": name, "port": 0 if BLOCKS[kind].variadic else i} for i, w in enumerate(wired)]
        wired = [name]
    return Graph({"nodes": nodes, "edges": edges, "variables": [{"name": n, "value": v} for n, v in (values or VALUES).items()]}).summaries()["out"]


def lines(*args, **kw):
    return (result(*args, **kw)["literal"] or {"lines": []})["lines"]


def test_the_density_of_a_sum_of_two_uniforms():
    assert lines([U(0, "m"), U(0, "m")], "add")[0] == r"f(x) = \frac{m-\left|x - m\right|}{m^{2}},\; 0 \le x \le 2 m"
    assert r"\min" in lines([U(0, "a"), U(0, "b")], "add")[0]


@pytest.mark.parametrize("sources, block, first, where", [
    ([E("a"), E("b")], "add", r"f(x) = - \frac{e^{- \frac{x}{a}}}{b - a} + \frac{e^{- \frac{x}{b}}}{b - a},\; x \ge 0", None),
    ([U(0, "a"), U(0, "b"), U(0, "m")], "add", r"\text{densité exacte, en 6 intervalles}", r"\text{valable pour } a + b \le m,\; a \le b"),
    ([E("a"), E("b")], "div", r"F(x) = \frac{x}{x+\frac{a}{b}},\; x \ge 0", None)])
def test_a_ready_made_density_takes_the_letters_of_the_blocks(sources, block, first, where):
    found = lines(sources, block)
    assert found[0] == first and (where is None or found[-1] == where)
    assert not any("a = " in t for t in found)


def test_letters_equal_today_are_not_mixed_up():
    assert r"\int" in lines([E("a"), E("b")], "add", a=4, b=4)[0]


@pytest.mark.parametrize("sources, block, params, expected", [
    ([E("a"), N("b", "a")], "add", {}, [r"\frac{1}{a} e^{- \frac{x}{a}}", r"\left(y-b\right)"]),
    ([E("a"), N("b", "a")], "max", {}, [r"F_{2}(x) = \Phi\left(\frac{x - b}{a}\right)"]),
    ([E("a"), N("b", "a")], "mixture", {"p": "q"}, [r"q \, F_A(x) + \left(1 - q\right) \, F_B(x)"]),
    ([E("a")], "apply", {"f": "sqrt"}, [r"1-e^{- \frac{x}{a}}"]),
    ([E("a")], "apply", {"f": "abs"}, [r"\text{Exp}(\text{moyenne } a)"]),
    ([B("q"), B("q")], "logic", {"op": "and"}, ["P(Y=1) = q^{2}"]),
    ([B("q")], "logic", {"op": "not"}, ["P(Y=1) = 1 - q"])])
def test_an_operation_writes_its_inputs_with_letters(sources, block, params, expected):
    found = " ; ".join(lines(sources, block, params))
    assert all(t in found for t in expected), found


@pytest.mark.parametrize("op, value, text", [(">", 5, r"\frac{\left(2 a - k\right)^{2}}{2 a^{2}}"), ("<", 5, r"1-\frac{\left(2 a - k\right)^{2}}{2 a^{2}}"), ("<", 2, r"\frac{k^{2}}{2 a^{2}}")])
def test_the_chance_of_a_sum_beyond_a_threshold(op, value, text):
    found = lines([U(0, "a"), U(0, "a")], "compare", {"op": op, "value": "k"}, before="add", a=4, k=value)
    assert found[0] == f"P(A {op} k) = {text}" and "valable pour" in found[-1]


def test_a_variable_named_like_a_port_keeps_its_name():
    found = lines([E("A"), N("B", "A")], "compare", {"op": "<"}, A=3, B=2)
    assert found[0].startswith("P(A < B)") and r"F_{A}(x) = 1-e^{- \frac{x}{A}}" in found and r"F_{B}(x) = \Phi\left(\frac{x - B}{A}\right)" in found


@pytest.mark.parametrize("kind, params, text", [
    ("bernoulli", {"p": "q"}, "P(X=1) = q"), ("hypergeometric", {"size": 52, "good": "a", "n": 5}, r"\binom{a}{x}"),
    ("expert", {"low": "a", "mode": 7, "high": "m"}, r"\text{PERT}\left(a,\, 7,\, m\right)"),
    ("expert", {"low": "a", "mode": 7, "high": "m", "kind": "triangle"}, r"2 \left(x - a\right)"),
    ("extreme", {"loc": "m", "scale": "a", "shape": .1}, r"\text{GEV}\left(m,\, a,"),
    ("complex_normal", {"re": "a", "im": "b", "var": 1}, r"a + b \, i")])
def test_a_source_keeps_its_letters(kind, params, text):
    assert text in " ; ".join(lines([], kind, params))


def test_an_imaginary_mean_still_moves_the_draws():
    r = result([], "complex_normal", {"re": 1, "im": "a", "var": 1})
    assert np.allclose(np.ravel(r["mean"]), [1, 4])


def test_the_formula_in_numbers_does_not_borrow_the_letters_of_the_user():
    found = result([E("a"), E("b")], "add")["formula"]
    assert found[-1] == r"c_{1} = 6,\; c_{2} = 4" and not any("a" in t.replace("frac", "") for t in found)


def test_a_condition_unrelated_to_x_keeps_its_letters():
    r = result([E("a"), E("b")], "conditional", {"op": ">", "value": "k"})
    assert r["literal"]["lines"][0] == r"X \sim \text{Exp}(\text{moyenne } a)" and "sans lien" in r["literal"]["lines"][-1]
    assert r["expected"]["tex"] == "a"
