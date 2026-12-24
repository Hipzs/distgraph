"""Conversion en décibels."""
import numpy as np
import pytest

from distgraph import (complex_normal, constant, constant_modulus, discrete, exponential, gamma, given, normal, sample,
                       uniform, variable)
from distgraph.graph import Graph

EULER = 10 * np.euler_gamma / np.log(10)


def test_constants():
    assert constant(100).db().mean() == pytest.approx(20) and constant(100).db("amplitude").mean() == pytest.approx(40)
    assert constant(-10).db("amplitude").mean() == pytest.approx(20)
    assert discrete([1, 10], [.5, .5]).db().law().values.tolist() == [0, 10]
    assert constant_modulus(10).db("amplitude").mean() == pytest.approx(20)


@pytest.mark.parametrize("y", [
    exponential(4).db(), gamma(3, 2).db(), uniform(1, 5).db(), uniform(0, 1).db(), normal(0, 2).db("amplitude"),
    normal(1, 1).db("amplitude"), complex_normal(0, 3).db("amplitude"), complex_normal(2, 1).db("amplitude"),
    abs(complex_normal(0, 3)).db("amplitude"), abs(complex_normal(2, 1)).db("amplitude"), normal(1, .5).apply("exp").db(),
    (complex_normal(0, 3).abs2() + 0.5).db()])
def test_matches_simulation(y):
    s, = sample(400_000, y, seed=1)
    assert y.exact and y.mean() == pytest.approx(s.mean(), abs=5 * s.std() / 632) and y.std() == pytest.approx(s.std(), rel=0.01)
    q = np.quantile(s, [.05, .5, .95])
    assert y.cdf(q) == pytest.approx([.05, .5, .95], abs=0.004)


def test_known_values():
    y = complex_normal(0, 5).abs2().db()
    assert y.mean() == pytest.approx(10 * np.log10(5) - EULER) and y.std() == pytest.approx(5.5700, abs=1e-3)
    assert complex_normal(0, 5).db("amplitude").mean() == pytest.approx(y.mean())
    x = exponential(1)
    assert given(x, x.db() > 0).mean() == pytest.approx(2)


def test_refusals():
    for bad in (normal(0, 1).db(), constant(0).db(), constant(-1).db(), constant(0).db("amplitude")):
        with pytest.raises(ValueError, match="décibels"):
            bad.mean()
    with pytest.raises(ValueError, match="Amplitude"):
        complex_normal().db()
    with pytest.raises(ValueError, match="power"):
        exponential(1).db("x")


def test_vector():
    v = complex_normal(0, 2).vector(4).db("amplitude")
    assert v.dim == 4 and v[1].exact and v[1].mean() == pytest.approx(10 * np.log10(2) - EULER)


def test_formulas():
    s, a = variable("sigma", 2), variable("A", 3)
    w = complex_normal(0, s ** 2)
    for y in (w.abs2().db(), w.db("amplitude"), abs(w).db("amplitude")):
        lines = y.literal_formula()
        assert r"\log_{10}" in lines[0] and r"\sigma" in lines[-1] and r"\gamma" in lines[-1]
    assert r"\log_{10}\left(A\right)" in constant(a).db("amplitude").literal_formula()[0]
    assert r"\psi" in w.abs2().repeat(4, "sum").db().literal_formula()[-1]


@pytest.mark.parametrize("kind", ["power", "amplitude"])
def test_block(kind):
    g = Graph({"nodes": [{"id": "x", "type": "exponential", "name": "x"}, {"id": "d", "type": "db", "name": "d", "params": {"kind": kind}}],
               "edges": [{"from": "x", "to": "d"}]})
    r = g.summaries()["d"]
    print(r["formula"], r["expectation"])
    assert r["exact"] and r"\log_{10}" in r["formula"][0]
    scope = {}
    exec(g.to_python(), scope)
    assert scope["d"].mean() == pytest.approx(r["mean"])
