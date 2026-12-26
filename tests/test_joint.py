import json
import math

import numpy as np
import pytest

from distgraph import Graph, complex_normal, dependence, die, exponential, from_scipy, given, normal, student, uniform
from distgraph.engine import evaluate


def run(rv):
    law, = evaluate([rv])
    if isinstance(law, ValueError):
        raise law
    json.dumps(rv.detail[1], allow_nan=False)
    return law.mean, law.exact, rv.detail[1]


@pytest.mark.parametrize("measure", ["pearson", "spearman", "explained"])
@pytest.mark.parametrize("make, rho", [
    (lambda: (lambda x, w: (x, 2 * x + 3 * w))(normal(1, 1), normal(0, 1)), 2 / 13 ** .5),
    (lambda: (lambda x, w: (x - w, x + w))(normal(0, 1), normal(0, 2)), (1 - 4) / 5),
    (lambda: (lambda x: (x, 1 - 4 * x))(normal(0, 1)), -1),
    (lambda: (die(), exponential(2)), 0), (lambda: (die(), die()), 0),
])
def test_exact_and_simulated_agree(make, rho, measure):
    want = {"pearson": rho, "spearman": 6 / math.pi * math.asin(rho / 2), "explained": rho * rho}[measure]
    value, exact, _ = run(dependence(*make(), measure))
    assert exact and value == pytest.approx(want, abs=1e-9)
    value, exact, d = run(dependence(*make(), measure, method="simulation"))
    assert not exact and value == pytest.approx(want, abs=.015) and not d["independent"]


def test_known_dependences():
    d = die()
    value, exact, out = run(dependence(d, d + die()))
    assert not exact and value == pytest.approx(.5 ** .5, abs=.01)
    assert len(out["cells"]) == 36 and sum(c[2] for c in out["cells"]) == pytest.approx(1)
    assert out["follow"][1] == pytest.approx([k + 3.5 for k in range(1, 7)], abs=.06)
    # Corrélation nulle, et pourtant Y se déduit de X.
    x = normal(0, 1)
    _, _, out = run(dependence(x, x.apply("square")))
    assert abs(out["pearson"]) < .03 and out["explained"][0] > .98 and out["explained"][1] < .02
    assert run(dependence(uniform(0, 1), uniform(0, 1), method="simulation"))[2]["explained"][0] < .005


def test_complex_inputs():
    z, w = complex_normal(0, 1), complex_normal(0, 1)
    same, exact, _ = run(dependence(z, z + w, part="real"))
    assert exact and same == pytest.approx(.5 ** .5)
    assert run(dependence(z, z + w, part="real", method="simulation"))[0] == pytest.approx(.5 ** .5, abs=.015)
    # |z|² et |z + w|² : corrélation |ρ|² ; les modules en sont proches.
    assert run(dependence(z.abs2(), (z + w).abs2()))[0] == pytest.approx(.5, abs=.02)
    assert run(dependence(z, z + w))[0] == pytest.approx(.5, abs=.04)


def test_refusals_and_conditions():
    with pytest.raises(ValueError, match="même chose"):
        run(dependence(normal(), 3))
    with pytest.raises(ValueError, match="infinie"):
        run(dependence(student(1.5), normal()))
    x = student(1.5)
    assert run(dependence(x, x + normal(), "spearman"))[0] > .5
    with pytest.raises(ValueError, match="Mesure"):
        dependence(normal(), normal(), "x")
    x, y = die(), die()
    assert run(dependence(given(x, x > 2), y))[1]


def test_block():
    g = {"variables": [{"name": "w", "value": 2}], "nodes": [
        {"id": "a", "type": "normal", "name": "a", "params": {"sigma": "w"}}, {"id": "b", "type": "normal", "name": "b", "params": {}},
        {"id": "c", "type": "add", "name": "c"}, {"id": "j", "type": "joint", "name": "j", "params": {}}],
        "edges": [{"from": "a", "to": "c", "port": 0}, {"from": "b", "to": "c", "port": 0}, {"from": "a", "to": "j", "port": 0}, {"from": "c", "to": "j", "port": 1}]}
    r = Graph(g).summaries()["j"]
    assert r["exact"] and r["mean"] == pytest.approx(2 / 5 ** .5) and r["versus"]["kind"] == "joint" and any("rho" in l for l in r["formula"])
    scope = {}
    exec(Graph(g).to_python(), scope)
    from distgraph.sweep import sweep
    rows = sweep(Graph(g), ["j"], [{"w": 1}, {"w": 3}], budget=30)
    assert [q["j"]["mean"] for q in rows] == pytest.approx([.5 ** .5, 3 / 10 ** .5])
