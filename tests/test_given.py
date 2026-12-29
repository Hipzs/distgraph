"""Lois conditionnelles : given(x, condition)."""
import numpy as np
import pytest
from scipy import stats

from distgraph import (complex_normal, die, discrete, exponential, given, maximum, normal, product, sample, uniform,
                       variable, where)
from distgraph.graph import Graph


def rejection(x, cond, n=600_000):
    a, c = sample(n, x, cond, seed=3)
    return a[c != 0]


def check(x, cond, exact=True):
    y = given(x, cond)
    assert y.exact is exact
    r = rejection(x, cond)
    e = 5 * r.std() / np.sqrt(len(r)) + 1e-9
    assert abs(y.mean() - r.mean()) < e * (1 if exact else 2) and y.std() == pytest.approx(r.std(), rel=0.03)
    if not x.is_complex:
        t = np.quantile(r, [.1, .3, .5, .7, .9]) + 1e-6
        assert y.cdf(t) == pytest.approx([(r <= v).mean() for v in t], abs=0.01)
    return y


def test_discrete():
    a, b = die(), die()
    assert given(a, a > 3).law().values.tolist() == [4, 5, 6]
    y = check(a, a + b >= 9)
    assert y.mean() == pytest.approx((3 + 4 * 2 + 5 * 3 + 6 * 4) / 10)
    check(a + b, maximum(a, b).eq(5))


def test_bayes_alarm():
    target = discrete([1, 0], [.1, .9])
    alarm = where(target, discrete([1, 0], [.9, .1]), discrete([1, 0], [.05, .95]))
    assert given(target, alarm).mean() == pytest.approx(.09 / .135) and given(target, alarm).exact
    power = where(target, exponential(5), exponential(1))
    ref = .1 * np.exp(-.6) / (.1 * np.exp(-.6) + .9 * np.exp(-3))
    y = given(target, power > 3)
    assert y.exact and y.mean() == pytest.approx(ref)


@pytest.mark.parametrize("cond", [
    lambda x: x > 1, lambda x: x < 0.5, lambda x: product(x > 0, x < 2), lambda x: maximum(x > 2, x < -1),
    lambda x: abs(x) > 1.5, lambda x: 3 - 2 * x > 1, lambda x: x.apply("square") < 1, lambda x: x.apply("exp") > 2,
    lambda x: 1 < x / 2])
def test_condition_on_the_variable_itself(cond):
    x = normal(0.5, 1)
    check(x, cond(x))


def test_truncated_moments():
    x = normal(0, 1)
    y, ref = given(x, x > 3), stats.truncnorm(3, np.inf)
    assert (y.mean(), y.std()) == pytest.approx((ref.mean(), ref.std()), rel=1e-6)
    e = exponential(2)
    assert given(e, e > 5).mean() == pytest.approx(7) and given(e, e > 5).std() == pytest.approx(2)     # sans mémoire
    u = uniform(0, 1)
    assert given(u, u > 0.25).mean() == pytest.approx(0.625)


def test_continuous_with_discrete_cause():
    d, w = die(), normal(0, 1)
    check(d + w, d > 4)


def test_gaussian_equality():
    x, y = normal(1, 2), normal(0, 1)
    z = given(x, (x + y).eq(3))
    assert z.exact and z.mean() == pytest.approx(1 + 4 / 5 * 2) and z.std() ** 2 == pytest.approx(4 / 5)
    near = rejection(x, abs(x + y - 3) < 0.05, 2_000_000)
    assert near.mean() == pytest.approx(z.mean(), abs=0.02) and near.std() == pytest.approx(z.std(), abs=0.02)
    a, b = complex_normal(0, 4), complex_normal(0, 1)
    c = given(a, (a + b).eq(complex_normal(0, 1)))
    assert c.is_complex and c.std() ** 2 == pytest.approx(4 - 16 / 6)
    s, t = variable("s1", 2), variable("s2", 1)
    x, y = normal(0, s), normal(0, t)
    text = given(x, (x + y).eq(variable("m", 3))).literal_formula()
    assert "s_{" in text[0] and "m" in text[-1] and r"\approx 2{,}4" in text[-1]


def test_simulated_and_independent():
    x, y = exponential(1), exponential(2)
    check(x, x > y)          # une intégrale sur x, sans tirage
    assert given(x, y > 1).mean() == 1 and given(x, y > 1).exact
    z = given(x, x > 1)
    assert (z - x).std() == pytest.approx(2 ** .5, rel=0.02)       # nouveau tirage
    assert given(complex_normal(), exponential() > 1).exact
    w = complex_normal()
    assert abs(given(w, abs(w) > 1).sample(20_000, seed=0)).min() > 1


def test_impossible_or_rare():
    x, y = normal(0, 1), exponential(1)
    assert given(x, x > 40).mean() == pytest.approx(40.02496884, abs=1e-6)         # rare, mais possible
    for bad in (given(die(), die() > 7), given(uniform(0, 1), uniform(0, 1) > 2), given(y, y.eq(2))):
        with pytest.raises(ValueError, match="jamais"):
            bad.mean()
    with pytest.raises(ValueError, match="rare"):
        given(y, y * exponential(1) > 300).mean()
    with pytest.raises(ValueError, match="nombres"):
        given(x.vector(3), x > 0)


@pytest.mark.parametrize("op, p", [(">", 1 / 6), (">=", 2 / 6), ("==", 1 / 6)])
def test_compare_with_a_typed_value(op, p):
    g = Graph({"variables": [{"name": "m", "value": 4}], "nodes": [{"id": "x", "type": "die", "name": "x"},
              {"id": "t", "type": "compare", "name": "t", "params": {"op": op, "value": "m+1"}}], "edges": [{"from": "x", "to": "t"}]})
    scope = {}
    exec(g.to_python(), scope)
    assert g.variable("t").mean() == pytest.approx(p) == scope["t"].mean()


def test_block():
    g = Graph({"nodes": [{"id": "x", "type": "normal", "name": "x"}, {"id": "c", "type": "constant", "name": "c", "params": {"value": 1}},
                         {"id": "t", "type": "compare", "name": "t"}, {"id": "g", "type": "given", "name": "g"}],
               "edges": [{"from": "x", "to": "t", "port": 0}, {"from": "c", "to": "t", "port": 1},
                         {"from": "x", "to": "g", "port": 0}, {"from": "t", "to": "g", "port": 1}]})
    r = g.summaries()["g"]
    p = stats.norm.sf(1)
    assert r["exact"] and r["given"] == pytest.approx(p) and r["mean"] == pytest.approx(stats.norm.pdf(1) / p)
    assert r"\mid X > 1)" in r["formula"][0] and "E[X" in r["expectation"]
    exec(g.to_python(), {})
