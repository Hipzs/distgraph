"""Étudier un projet : origine de l'incertitude, budget, ignorance, calcul à l'envers, meilleur réglage, scénarios, preuve."""
import json
import math

import pytest
from scipy import stats

from distgraph import analysis, api
from distgraph.graph import Graph
from distgraph.optimize import optimize
from distgraph.solve import solve, solve_all
from distgraph.sweep import sweep


def make(nodes, wires="", **variables):
    return {"nodes": [{"id": i, "type": t, "name": i, "params": p} for i, t, p in nodes],
            "edges": [{"from": w.split(">")[0], "to": w.split(">")[1].split(":")[0], "port": int((w + ":0").split(":")[1])} for w in wires.split()],
            "variables": [{"name": k, "value": v} for k, v in variables.items()]}


PART = make([("d", "normal", {"mu": "centre", "sigma": "ecart"}), ("t", "tolerance", {"low": 19.94, "high": 20.06})], "d>t", centre=20.02, ecart=.02)


def bars(out):
    return {name: (alone, total) for part in out["report"] if "bars" in part for name, total, alone in part["bars"]}


def test_influence_matches_the_ishigami_reference():
    wave = {"a": -math.pi, "b": math.pi}
    g = Graph(make([("a", "uniform", wave), ("b", "uniform", wave), ("c", "uniform", wave), ("f", "formula", {"formula": "sin(A)+7*sin(B)^2+0.1*C^4*sin(A)"})], "a>f:0 b>f:1 c>f:2"))
    got = bars(analysis.influence(g, "f"))
    for name, alone, total in (("a", .3139, .5576), ("b", .4424, .4424), ("c", 0, .2437)):
        assert got[name] == pytest.approx((alone, total), abs=.02)


def test_influence_follows_shared_sources_and_refuses_constants():
    g = Graph(make([("a", "normal", {"sigma": 1}), ("b", "normal", {"sigma": 3}), ("s", "add", {}), ("z", "add", {})], "a>s b>s a>z s>z"))
    got = bars(analysis.influence(g, "z"))           # z = 2a + b : 4 contre 9
    assert got["a"][0] == pytest.approx(4 / 13, abs=.02) and got["b"][0] == pytest.approx(9 / 13, abs=.02)
    with pytest.raises(ValueError, match="nombre fixe"):
        analysis.influence(Graph(make([("c", "constant", {"value": 3})])), "c")


def test_uncertainty_budget_is_the_law_of_propagation():
    g = Graph(make([("p", "normal", {"mu": 10, "sigma": .1}), ("q", "normal", {"mu": 5, "sigma": .2}), ("f", "formula", {"formula": "A*B"})], "p>f:0 q>f:1"))
    report = analysis.influence(g, "f")["report"]
    table = next(p["table"] for p in report if p.get("table", {}).get("head", [""])[-1] == "Part")
    rows = {r[0]: r for r in table["rows"]}
    assert rows["p"][3] == pytest.approx(5) and rows["q"][3] == pytest.approx(10)
    figures = dict(next(p["stats"] for p in report if "stats" in p))
    assert figures["Incertitude type"] == pytest.approx(math.hypot(.5, 2))
    assert any("s'accordent" in p.get("text", "") for p in report)


def test_ignorance_separates_the_two_kinds():
    data = make([("m", "normal", {"mu": 0, "sigma": 2}), ("e", "normal", {"mu": 0, "sigma": 1}), ("s", "add", {})], "m>s e>s")
    with pytest.raises(ValueError, match="connais mal"):
        analysis.ignorance(Graph(data), "s")
    data["nodes"][0]["unknown"] = True
    report = analysis.ignorance(Graph(data), "s")["report"]
    figures = {k: v for p in report for k, v in p.get("stats", [])}
    assert figures["Part de l'ignorance"]["p"] == pytest.approx(4 / 5, abs=.03)
    assert figures["Au plus haut (95 %)"] == pytest.approx(2 * 1.645, abs=.25)
    vague = json.loads(json.dumps(PART))
    vague["variables"][0]["spread"] = .01
    json.dumps(analysis.ignorance(Graph(vague), "t"), allow_nan=False)


def test_solve_for_a_quantile_a_probability_and_a_block_setting():
    g = Graph(PART)
    assert solve(g, "d", "centre", 20.06, stat="quantile", level=.99)["value"] == pytest.approx(20.06 - .02 * stats.norm.ppf(.99))
    assert solve(g, "d", "centre", .1, stat="below", level=20)["value"] == pytest.approx(20 - .02 * stats.norm.ppf(.1))
    assert solve(g, "d", "ecart", .05, stat="std")["value"] == pytest.approx(.05)
    assert solve(g, "t", "t/high", .1)["value"] == pytest.approx(20.02 + .02 * stats.norm.isf(.1 - stats.norm.cdf(-4)), abs=1e-6)
    both = solve_all(g, "t", ["centre", "ecart", "t/low"], .01)
    assert "value" in both[0] and "value" in both[1] and "error" in both[2]
    assert Graph(PART).solve("d", "centre", 20.06, "quantile", .99) == pytest.approx(20.0135, abs=1e-3)
    with pytest.raises(ValueError, match="Quantile"):
        solve(g, "d", "centre", 20, stat="quantile", level=2)


def test_optimize_finds_the_cheapest_allowed_setting():
    limit = {"node": "t", "stat": "mean", "op": "<=", "value": .001}
    out = optimize(Graph(PART), [{"name": "ecart", "from": .001, "to": .1}, {"name": "centre", "from": 19.9, "to": 20.1}], {"text": "1/ecart", "sense": "min"}, limit)
    assert out["ok"] and out["values"]["ecart"] == pytest.approx(.06 / stats.norm.isf(.0005), rel=.003) and out["values"]["centre"] == pytest.approx(20, abs=.003)
    whole = make([("x", "normal", {"mu": 0, "sigma": 1}), ("r", "repeat", {"n": 4, "agg": "max"})], "x>r")
    out = optimize(Graph(whole), [{"name": "r/n", "from": 1, "to": 200}], {"node": "r", "sense": "max"}, {"node": "r", "stat": "quantile", "at": .95, "op": "<=", "value": 3})
    assert out["values"]["r/n"] == math.floor(math.log(.95) / stats.norm.logcdf(3))
    out = optimize(Graph(PART), [{"name": "ecart", "from": .05, "to": .1}], {"text": "1/ecart"}, limit)
    assert not out["ok"] and out["values"]["ecart"] == pytest.approx(.05)


def test_scenarios_give_an_interval():
    row = sweep(Graph(PART), ["d"], [{"centre": 10}], more=True)[0]["d"]
    assert row["low"] == pytest.approx(10 - .02 * 1.6449, abs=1e-5) and row["high"] == pytest.approx(10 + .02 * 1.6449, abs=1e-5)


def test_proof_is_repeatable_and_warns():
    sure = make([("n", "poisson", {"lam": 3}), ("x", "exponential", {}), ("s", "losses", {})], "n>s:0 x>s:1")
    out = analysis.proof(Graph(sure))
    assert out["ok"] and out == analysis.proof(Graph(sure))
    moved = json.loads(json.dumps(sure))
    moved["nodes"][0]["x"] = 500
    assert analysis.fingerprint(moved) == analysis.fingerprint(sure)
    moved["nodes"][1]["params"] = {"lam": 2}
    assert analysis.fingerprint(moved) != analysis.fingerprint(sure)
    few = {**sure, "draws": 10_000}
    few["nodes"] = [*sure["nodes"], {"id": "c", "type": "compare", "name": "c", "params": {"op": ">", "value": 25}}]
    few["edges"] = [*sure["edges"], {"from": "s", "to": "c", "port": 0}]
    assert not api.proof({"graph": few})["ok"]


def test_routes_and_version():
    assert {"/api/influence", "/api/ignorance", "/api/proof", "/api/optimize"} <= set(api.ROUTES)
    from pathlib import Path
    assert f'version = "{analysis.VERSION}"' in (Path(__file__).parents[1] / "pyproject.toml").read_text()
    with pytest.raises(ValueError, match="Tirages"):
        api.evaluate({"graph": {**PART, "draws": 3}}, "p.json")
