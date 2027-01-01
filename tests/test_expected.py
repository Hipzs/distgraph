"""Espérance écrite avec les variables du projet, comparée ici à des formules posées à la main."""
import pytest

from distgraph.blocks import BLOCKS, catalog
from distgraph.graph import Graph

VALUES = {"a": 2, "b": 3, "p": .3, "n": 5}
LAWS = {"N": ("normal", {"mu": "a", "sigma": "b"}), "M": ("normal", {"mu": "b", "sigma": 1}), "X": ("exponential", {"mean": "a"}), "Y": ("exponential", {"mean": "b"}), "U": ("uniform", {"a": "a", "b": "b"}),
        "P": ("poisson", {"lam": "a"}), "B": ("bernoulli", {"p": "p"}), "Z": ("complex_normal", {"var": "b", "re": "a"}), "V": ("normal", {"mu": "a", "sigma": 1, "dim": "n"}), "D": ("drawn", {"shape": "0:1 ; 1:1"})}


def expected(kind, inputs, **params):
    nodes = [{"id": i, "type": LAWS[i][0], "name": i, "params": LAWS[i][1]} for i in dict.fromkeys(inputs)] + [{"id": "out", "type": kind, "name": "out", "params": params}]
    edges = [{"from": i, "to": "out", "port": 0 if BLOCKS[kind].variadic else k} for k, i in enumerate(inputs)]
    r = Graph({"nodes": nodes, "edges": edges, "variables": [{"name": k, "value": v} for k, v in VALUES.items()]}).summaries()["out"]
    assert "error" not in r, r
    return r


@pytest.mark.parametrize("kind, inputs, params, tex", [
    ("die", "", {"sides": "n"}, r"\frac{n + 1}{2}"),
    ("binomial", "", {"n": "n", "p": "p"}, "n p"),
    ("beta", "", {"a": "a", "b": "b"}, r"\frac{a}{a + b}"),
    ("table", "", {}, None),
    ("extreme", "", {"loc": "a", "scale": "b", "shape": 0}, r"a + \gamma b"),
    ("add", "NX", {}, "2 a"),                                   # loi simulée, espérance exacte
    ("add", "XY", {}, "a + b"),
    ("mul", "XY", {}, "a b"),
    ("mul", "XX", {}, "2 a^{2}"),                               # le même tirage deux fois
    ("sub", "XX", {}, "0"),
    ("add", "DX", {}, r"0{,}5 + a"),
    ("max", "XX", {}, None),
    ("max", "XY", {}, r"a - \frac{a b}{a + b} + b"),
    ("min", "XY", {}, r"\frac{a b}{a + b}"),
    ("mixture", "XY", {"p": "p"}, r"a p + b \left(1 - p\right)"),
    ("repeat", "P", {"n": "n", "agg": "sum"}, "a n"),
    ("repeat", "B", {"n": "n", "agg": "max"}, r"1 - \left(1 - p\right)^{n}"),
    ("formula", "N", {"formula": "A^2/b"}, r"\frac{a^{2}}{b} + b"),
    ("compare", "N", {"op": ">", "value": "b"}, r"\Phi\left(\frac{a - b}{b}\right)"),
    ("compare", "XY", {"op": ">"}, r"\frac{a}{a + b}"),
    ("apply", "Z", {"f": "abs2"}, "a^{2} + b"),
    ("reduce", "V", {"agg": "sum"}, "a n"),
    ("reduce", "V", {"agg": "element", "i": 2}, "a"),
    ("max", "NU", {}, None),                                    # pas de forme simple : on le dit
])
def test_formulas(kind, inputs, params, tex):
    got = expected(kind, inputs, **params).get("expected")
    if kind == "table":
        assert got is None                                      # aucune variable
    elif inputs == "XX" and kind == "max":
        assert got["tex"] in (None, "a")
    else:
        assert got["tex"] == tex


@pytest.mark.parametrize("kind, inputs, params", [
    ("tolerance", "N", {"low": 0, "high": "b"}), ("apply", "N", {"f": "abs"}), ("apply", "X", {"f": "sqrt"}), ("apply", "U", {"f": "log"}), ("apply", "P", {"f": "exp"}), ("affine", "P", {"a": "a", "b": "b"}),
    ("max", "NM", {}), ("compare", "U", {"op": ">", "value": 2.5}), ("threshold", "N", {"p": "p"}), ("div", "YU", {}), ("mul", "NNXU", {}), ("repeat", "U", {"n": "n", "agg": "mean"})])
def test_formula_exists_and_matches_the_value(kind, inputs, params):
    r = expected(kind, inputs, **params)
    assert r["expected"]["tex"] and any(v in r["expected"]["tex"] for v in "abp")
    assert r["expected"]["value"] == pytest.approx(r["mean"], abs=5 * r["std"] / 400 + 1e-6)


def test_large_powers_are_not_expanded():
    """Un maximum de cent tirages comparé à un seuil : la formule reste courte, et la mémoire aussi."""
    nodes = [{"id": "x", "type": "exponential", "name": "x", "params": {"mean": "a"}}, {"id": "m", "type": "repeat", "name": "m", "params": {"n": 100, "agg": "max"}},
             {"id": "c", "type": "compare", "name": "c", "params": {"op": ">", "value": "b"}}]
    r = Graph({"nodes": nodes, "edges": [{"from": "x", "to": "m", "port": 0}, {"from": "m", "to": "c", "port": 0}], "variables": [{"name": "a", "value": 2}, {"name": "b", "value": 9}]}).summaries()["c"]
    assert r["expected"]["tex"] and len(r["expected"]["tex"]) < 90 and r["expected"]["value"] == pytest.approx(r["mean"])


def test_infinite_mean_has_no_formula():
    assert expected("div", "UN")["expected"] == {"tex": None}


def test_vector_blocks_moved():
    blocks = {b["type"]: b for b in catalog()}
    assert blocks["vector"]["group"] == "Lois de probabilité" and blocks["vector"]["law"] and blocks["reduce"]["group"] == blocks["max"]["group"] == "Échantillons et ordre"
    assert blocks["component"]["old"] and "Vecteurs" not in {b["group"] for b in blocks.values()}
    old = expected("component", "V", i=2)                       # anciens projets
    assert old["mean"] == expected("reduce", "V", agg="element", i=2)["mean"] == 2


@pytest.mark.parametrize("kind, inputs, params, std, median", [
    ("uniform", "", {"a": 0, "b": "a"}, r"\frac{a}{\sqrt{12}}", r"\frac{a}{2}"),
    ("exponential", "", {"mean": "a"}, "a", r"a \ln{\left(2 \right)}"),
    ("bernoulli", "", {"p": "p"}, r"\sqrt{p \left(1 - p\right)}", None),
    ("conditional", "X", {"op": ">", "value": "b"}, "a", r"a \ln{\left(2 \right)} + b"),
    ("max", "NU", {}, None, None),                              # pas de forme simple : les nombres suffisent
])
def test_spread(kind, inputs, params, std, median):
    r = expected(kind, inputs, **params)
    got = r.get("spread") or {}
    assert [(got.get(k) or {}).get("tex") for k in ("std", "median")] == [std, median]
    for k, value in (("std", r["std"]), ("median", r["quantiles"][2][1])):
        if k in got:
            assert got[k]["value"] == pytest.approx(value, rel=1e-4)


@pytest.mark.parametrize("kind, inputs, params, var, five", [
    ("uniform", "", {"a": 0, "b": "a"}, r"\frac{a^{2}}{12}", r"\frac{a}{20}"),
    ("exponential", "", {"mean": "a"}, "a^{2}", r"a \ln{\left(\frac{20}{19} \right)}"),
    ("normal", "", {"mu": "a", "sigma": "b"}, "b^{2}", r"a - 1{,}645 b"),
])
def test_variance_and_quantiles(kind, inputs, params, var, five):
    r = expected(kind, inputs, **params)
    assert r["spread"]["var"]["tex"] == var and r["spread"]["var"]["value"] == pytest.approx(r["std"] ** 2)
    assert r["spread"]["quantiles"][0]["tex"] == five
    assert [q["value"] for q in r["spread"]["quantiles"]] == pytest.approx([v for _, v in r["quantiles"]], rel=1e-4)
