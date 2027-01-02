import json

import numpy as np
import pytest
from scipy import stats

from distgraph import Graph, complex_normal, constant, exponential, from_scipy, gamma, maximum, normal, rayleigh, student, uniform
from distgraph.engine import ExactSolver, evaluate
from distgraph.nature import Nature
from distgraph.profile import profile


def of(rv, **options):
    solver = ExactSolver()
    law, = evaluate([rv], solver=solver, **options)
    out = profile(law, Nature(solver)(rv, law))
    json.dumps(out, allow_nan=False)
    return out


@pytest.mark.parametrize("rv, d", [(normal(2, 3), stats.norm(2, 3)), (exponential(2), stats.expon(scale=2)), (gamma(3, 2), stats.gamma(3, scale=2)), (uniform(1, 4), stats.uniform(1, 3)),
                                   (rayleigh(2), stats.rayleigh()), (from_scipy(stats.beta(2, 5)), stats.beta(2, 5)), (student(12), stats.t(12))])
def test_continuous(rv, d):
    p = of(rv)
    skew, kurt = d.stats("sk")
    assert p["exact"] and not p["sticks"] and p["skew"] == pytest.approx(skew, abs=2e-3) and p["kurtosis"] == pytest.approx(kurt + 3, rel=3e-3)
    assert p["entropy"] == pytest.approx(d.entropy() / np.log(2), abs=5e-3)
    x = np.array(p["x"])
    assert np.array(p["pdf"])[5:-5] == pytest.approx(d.pdf(x)[5:-5], rel=2e-2, abs=2e-3)
    assert p["cdf"] == pytest.approx(d.cdf(p["edges"]))
    assert p["tail"][1] == pytest.approx(d.sf(p["tail"][0]), abs=1e-12)
    lo, hi = d.support()
    assert p["support"] == [None if np.isinf(lo) else pytest.approx(lo), None if np.isinf(hi) else pytest.approx(hi)]


def test_shape_words():
    assert of(exponential(2))["hazard"][20:200] == pytest.approx([.5] * 180, rel=1e-2)       # sans mémoire : risque constant
    assert of(uniform(0, 1))["mode"] is None and of(normal(1, 1))["mode"] == pytest.approx(1, abs=.05)
    assert of(student(3))["kurtosis"] is None and of(student(1))["mean"] is None


def test_discrete():
    d = stats.binom(10, .3)
    p = of(from_scipy(d))
    skew, kurt = d.stats("sk")
    assert p["sticks"] and p["skew"] == pytest.approx(skew) and p["kurtosis"] == pytest.approx(kurt + 3) and p["mode"] == 3
    assert p["entropy"] == pytest.approx(d.entropy() / np.log(2)) and p["hazard"][-1] <= 1
    one = of(constant(3))
    assert one["skew"] is None and one["x"] == [3.0]
    assert len(of(from_scipy(stats.poisson(9000)))["x"]) < 1500


def test_simulated_and_mixed():
    x = normal()
    s = of(x * normal() + x * normal() + x * normal() + x)            # quatre tirages liés : simulé
    assert not s["exact"] and s["skew"] == pytest.approx(0, abs=.15)
    p = of(normal() * normal())
    assert p["exact"] and p["kurtosis"] == pytest.approx(9, rel=.01) and p["skew"] == pytest.approx(0, abs=.15)
    m = of(maximum(normal(), 0))
    assert [round(x, 6) for x, _ in m["atoms"]] == [0] and m["atoms"][0][1] == pytest.approx(.5, abs=.01) and m["entropy"] is None
    assert max(m["pdf"]) < .5


def test_block():
    g = {"nodes": [{"id": "z", "type": "complex_normal", "name": "z"}, {"id": "v", "type": "vector", "name": "v"}, {"id": "p", "type": "profile", "name": "p", "params": {"part": "real"}},
                   {"id": "q", "type": "profile", "name": "q", "params": {"element": 3}}, {"id": "e", "type": "profile", "name": "e"}, {"id": "o", "type": "profile", "name": "o", "params": {"element": 99}}],
         "edges": [{"from": "z", "to": "p", "port": 0}, {"from": "v", "to": "q", "port": 0}, {"from": "v", "to": "o", "port": 0}]}
    r = Graph(g).summaries()
    assert r["p"]["profile"]["std"] == pytest.approx(.5 ** .5) and r["q"]["profile"]["mean"] > 0 and "e" not in r and "8" in r["o"]["error"]
    json.dumps(r, allow_nan=False)
    assert "profile" not in Graph(g).to_python()
