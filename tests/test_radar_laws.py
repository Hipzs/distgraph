"""Student, Weibull, Rayleigh, Rice, Nakagami et K, face à SciPy, à la simulation et aux passages entre elles."""
import json

import numpy as np
import pytest
from scipy import stats

from distgraph import Graph, exponential, k_law, nakagami, rayleigh, rice, student, weibull
from distgraph.blocks import BLOCKS

X = np.linspace(-3, 6, 37)
SAME = [(rayleigh(3), stats.rayleigh(scale=1.5 ** .5)), (rice(2, 1), stats.rice(2 * 2 ** .5, scale=.5 ** .5)), (nakagami(2.5, 3), stats.nakagami(2.5, scale=3 ** .5)),
        (weibull(1.5, 2), stats.weibull_min(1.5, scale=2)), (student(4, 1, 2), stats.t(4, 1, 2))]


@pytest.mark.parametrize("rv, d", SAME, ids=lambda v: "")
def test_against_scipy(rv, d):
    law = rv.params["law"]
    assert law.cdf(X) == pytest.approx(d.cdf(X), abs=1e-12)
    assert (law.mean, law.std) == pytest.approx((d.mean(), d.std()))


@pytest.mark.parametrize("rv", [r for r, _ in SAME] + [k_law(.7, 3), k_law(.05), k_law(50, 2), student(1.5), student(1)])
def test_draws_follow_the_cdf(rv):
    x = rv.params["draw"](np.random.default_rng(1), 50_000)
    assert stats.kstest(x, rv.params["law"].cdf).pvalue > 1e-3
    assert rv.formula() and all(l.count("{") == l.count("}") for l in rv.formula())


def test_links_between_laws():
    for a, b in [(weibull(1, 2), exponential(2)), (weibull(2, 2), rayleigh(4)), (nakagami(1, 3), rayleigh(3)), (rayleigh(3).apply("square"), exponential(3)),
                 (rice(2, 1).apply("square"), abs_square()), (weibull(3, 2).apply("square"), weibull(1.5, 4))]:
        x = np.linspace(.01, 9, 20)
        assert np.array([(a > t).mean() for t in x]) == pytest.approx([(b > t).mean() for t in x], abs=1e-9)
    # K de grande forme : presque Rayleigh ; sa puissance moyenne est bien celle demandée.
    assert max(abs(k_law(50, 3).params["law"].cdf(X) - rayleigh(3).params["law"].cdf(X))) < .01
    assert k_law(.7, 3).apply("square").mean() == pytest.approx(3, rel=1e-3)


def abs_square():
    from distgraph import complex_normal
    return complex_normal(2, 1).abs2()


def test_infinite_moments():
    for df, mean in [(1.5, 0), (1, np.nan)]:
        g = Graph({"nodes": [{"id": "x", "type": "student", "name": "x", "params": {"df": df}}]})
        r = g.summaries()["x"]
        json.dumps(r, allow_nan=False)
        assert r["std"] is None and (r["mean"] == 0 if mean == 0 else r["mean"] is None)


@pytest.mark.parametrize("kind", ["student", "weibull", "rayleigh", "rice", "nakagami", "k_law"])
def test_formulas_with_variables(kind):
    names = [p.name for p in BLOCKS[kind].params if p.name != "dim"]
    values = {"df": 5, "loc": 1, "shape": 2.5, "scale": 2, "power": 3, "amplitude": 2, "var": 1.5}
    g = Graph({"variables": [{"name": "v" + str(i), "value": values[n]} for i, n in enumerate(names)],
               "nodes": [{"id": "x", "type": kind, "name": "x", "params": {n: "v" + str(i) for i, n in enumerate(names)}},
                         {"id": "t", "type": "threshold", "name": "t", "params": {"p": .1}}, {"id": "a", "type": "affine", "name": "a", "params": {"a": 2, "b": 0}},
                         {"id": "c", "type": "compare", "name": "c", "params": {"op": ">", "value": 2}}],
               "edges": [{"from": "x", "to": n, "port": 0} for n in "tac"]})
    out = g.summaries()
    assert out["x"]["literal"]["lines"] and all(out[i]["exact"] and not out[i].get("error") for i in "xtac"), out
    assert "v_{" in "".join(out["x"]["literal"]["lines"])


def test_refusals():
    for make in (lambda: k_law(80), lambda: weibull(0), lambda: rice(1, -1)):
        with pytest.raises(ValueError):
            make()
