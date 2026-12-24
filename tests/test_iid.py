"""Vecteurs de composantes indépendantes et de même loi : x.vector(n)."""
import numpy as np
import pytest
from scipy import stats
from test_literal import one

from distgraph import (complex_normal, constant_modulus, detect, die, discrete, exponential, from_scipy, normal,
                       sample, uniform, variable)
from distgraph.blocks import BLOCKS, LAWS
from distgraph.graph import Graph
from distgraph.laws import Discrete


@pytest.mark.parametrize("x", [normal(1, 2), uniform(2, 5), exponential(3), die(), complex_normal(1, 2),
                               constant_modulus(2), from_scipy(stats.beta(2, 5)), from_scipy(stats.poisson(3))])
def test_components_follow_the_law(x):
    v = x.vector(5)
    s = v.sample(100_000, seed=0)
    assert v.exact and s.shape == (100_000, 5)
    assert v.mean() == pytest.approx(np.full(5, x.mean())) and v.std() == pytest.approx(np.full(5, x.std()))
    assert np.abs(s.mean(0) - x.mean()).max() < 0.02 * x.std() and s.std(0) == pytest.approx(v.std(), rel=0.02)
    assert np.abs(np.corrcoef(s.T) - np.eye(5)).max() < 0.02
    assert "5 " in v.formula()[-1] and v[2].exact and v[2].mean() == pytest.approx(x.mean())
    lo, mid, hi = np.quantile(np.abs(s) if x.is_complex else s, [.05, .5, .95], axis=0)
    p = v.law().summary()["plot"]
    if not isinstance(x.law(), Discrete):       # quantile ambigu entre deux valeurs, sinon
        assert p["mid"] == pytest.approx(mid, abs=0.03 * x.std()) and p["hi"] == pytest.approx(hi, abs=0.05 * x.std())


@pytest.mark.parametrize("agg, k", [("max", 1), ("min", 1), ("kth_largest", 3), ("sum", 1), ("mean", 1), ("kth_smallest", 2)])
@pytest.mark.parametrize("x", [exponential(3), die(), normal(1, 2)])
def test_reduce_equals_repeat(x, agg, k):
    a, b = x.vector(6).reduce(agg, k), x.repeat(6, agg, k)
    assert a.exact and (a.mean(), a.std()) == pytest.approx((b.mean(), b.std()))


def test_signal_plus_noise_vector_is_exact():
    s, w = constant_modulus(2).vector(8), complex_normal(0, 1).vector(8)
    y = (s + w).abs2()
    assert y.exact
    for t, ref in ((y.reduce("sum"), stats.ncx2(16, 64, scale=.5)), (y.reduce("max"), None)):
        assert t.exact
        x = t.sample(100_000, seed=1)
        assert stats.kstest(x, ref.cdf if ref else t.cdf).statistic < 0.006
    d = detect(w.abs2().reduce("sum"), y.reduce("sum"), 1e-6)
    assert d.exact and d.mean() == pytest.approx(stats.ncx2(16, 64, scale=.5).sf(stats.gamma(8).isf(1e-6)), rel=1e-5)


def test_dependent_components_are_not_called_independent():
    x, c = exponential(1).vector(4), exponential(1)
    for v in (x + c, x + x.reduce("max"), x - x[0]):
        assert not v.exact
    d = die().vector(4)
    assert (d + d).exact and (d + d)[0].mean() == 7 and (d + d).reduce("max").exact
    assert (d + d)[1].law().values.tolist() == [2, 4, 6, 8, 10, 12]     # même tirage
    y = d[0] + d[1]
    assert y.mean() == pytest.approx(7, abs=0.03) and y.std() == pytest.approx(2 ** .5 * die().std(), abs=0.03)
    y = d[0] + d[0]
    assert y.std() == pytest.approx(2 * die().std(), abs=0.03)
    a, b = sample(50_000, x, x.reduce("max"), seed=0)
    assert np.array_equal(a.max(1), b)


def test_errors():
    for bad in (lambda: exponential().vector(0), lambda: (die() + 1).vector(3), lambda: die().vector(2).vector(2)):
        with pytest.raises(ValueError):
            bad()


def test_literal_size():
    n, s = variable("n", 6), variable("sigma", 2)
    v = complex_normal(0, s ** 2).vector(n).abs2()
    assert r"\sigma" in v.literal_formula()[0] and any(t.startswith("n ") for t in v.literal_formula())
    top = v.reduce("kth_largest", 2)
    assert r"\sum_{j=2}^{n}" in top.literal_formula()[-1]
    assert r"\Gamma\left(n\right)" in v.reduce("sum").literal_formula()[1]


@pytest.mark.parametrize("type", [t for types in LAWS.values() for t in types if t not in ("constant", "vector")])
def test_every_source_block_gives_a_vector(type):
    g = one({"dim": 4}, {}, type)
    v, x = g.variable("a"), one({}, {}, type).variable("a")
    assert v.dim == 4 and x.dim is None and v.exact and v.mean() == pytest.approx(np.full(4, x.mean()))
    exec(g.to_python(), {})
    assert g.summaries()["a"]["iid"]


def test_vector_block_without_matrix():
    v = one({"kind": "real", "corr": "iid", "n": "n", "var": "sd^2", "mean": "1"}, {"n": 5, "sd": 3}, "vector").variable("a")
    assert v.dim == 5 and v.std() == pytest.approx(np.full(5, 3)) and v.literal_formula()
    old = Graph({"nodes": [{"id": "a", "type": "vector", "name": "a", "params": {"cov": {"rows": [["1", "0.5"], ["0.5", "1"]]}}}]})
    assert old.variable("a").dim == 2 and not old.summaries()["a"]["iid"]
    assert BLOCKS["vector"].params[1].default == "iid"
    with pytest.raises(ValueError, match="une seule moyenne"):
        one({"corr": "iid", "mean": "0; 1"}, {}, "vector").variable("a")
