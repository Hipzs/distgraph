"""Seuil calculé d'après une probabilité, et probabilité d'après un seuil."""
import numpy as np
import pytest
from scipy import stats

from distgraph import (complex_normal, constant_modulus, die, exponential, given, maximum, normal, prob, sample,
                       threshold, uniform, variable)
from distgraph.graph import Graph
from test_formulas import latex_value

sigma, A, P, n = variable("sigma", 2), variable("A", 3), variable("Pfa", 1e-3), variable("n", 8)
noise = complex_normal(0, sigma ** 2)
real = normal(0, sigma)
STATS = {
    "normale": real, "décalée": normal(A, sigma), "exp": noise.abs2(), "somme": noise.abs2().repeat(n, "sum"),
    "rayleigh": abs(noise), "rice": abs(constant_modulus(A) + noise), "ncx2": (constant_modulus(A) + noise).abs2(),
    "uniforme": uniform(sigma, 5), "lognormale": normal(0, sigma).apply("exp"), "dB": noise.abs2().db(),
    "max": real.repeat(n, "max"), "min": noise.abs2().repeat(n, "min"),
    "k-ième": noise.abs2().repeat(n, "kth_largest", 3), "max dB": noise.abs2().repeat(n, "max").db(),
}


@pytest.mark.parametrize("side", ["above", "below"])
@pytest.mark.parametrize("p", [P, variable("Pfa", 0.3)])
@pytest.mark.parametrize("name", STATS)
def test_round_trip_and_formula(name, p, side):
    x = STATS[name]
    s = threshold(x, p, side)
    assert s.exact and s.std() == 0
    assert (prob(x > s) if side == "above" else prob(x < s)) == pytest.approx(float(p), rel=1e-6)
    lines = s.literal_formula()         # recoupée avec la valeur numérique
    assert lines and lines[0].startswith("s = ") and r"\text{Pfa}" in lines[0], lines


def test_reference_values():
    t = normal(0, 2).repeat(16, "max")
    assert threshold(t, 1e-3).mean() == pytest.approx(2 * stats.norm.ppf((1 - 1e-3) ** (1 / 16)))
    assert threshold(exponential(4), 1e-6).mean() == pytest.approx(-4 * np.log(1e-6), rel=1e-6)
    s = threshold(t, 1e-3)
    assert prob(normal(5, 2) > s) == pytest.approx(stats.norm.sf(s.mean(), 5, 2))
    assert (s + 3).mean() == pytest.approx(s.mean() + 3) and (s + 3).exact


def test_probability_of_a_given_threshold():
    T, env = variable("T", 6), {"e": np.e, "T": 6, r"\sigma": 2, "n": 8}
    x = noise.abs2()
    for y, ref in ((x > T, np.exp(-1.5)), (x < T, 1 - np.exp(-1.5)), (x.repeat(n, "max") > T, 1 - (1 - np.exp(-1.5)) ** 8),
                   (x.repeat(n, "min") > T, np.exp(-12)), (uniform(sigma, 9) > T, 3 / 7), (abs(noise) > T, np.exp(-9))):
        text = y.literal_formula()[0]
        assert y.mean() == pytest.approx(ref) and latex_value(text.split(" = ", 1)[1], env) == pytest.approx(ref), text
    assert (x > variable("T", -1)).literal_formula() is None        # hors du support
    assert (uniform(sigma, 9) > variable("T", 12)).literal_formula() is None


def test_detection_chain():
    s = threshold(noise.abs2(), P)
    y = (complex_normal(0, sigma ** 2 + A ** 2).abs2() > s)
    assert y.mean() == pytest.approx(1e-3 ** (4 / 13))
    text = y.literal_formula()
    assert text[0].startswith("P(X > s) = ") and any(t.startswith("s = ") for t in text)


def test_discrete_simulated_and_errors():
    s = threshold(die(), 0.2)
    assert s.mean() == 5 and prob(die() > s) == pytest.approx(1 / 6)
    t = threshold(die(), 0.2, "below")
    assert t.mean() == 2 and prob(die() < t) == pytest.approx(1 / 6)
    y = exponential()
    x = y * exponential() + y * exponential() + y * exponential()
    s = threshold(x, 0.01)
    assert not s.exact and prob(x > s) == pytest.approx(0.01, rel=0.1)
    with pytest.raises(ValueError, match="trop faible"):
        threshold(x, 1e-7).mean()
    with pytest.raises(ValueError, match="complexes"):
        threshold(noise, .1)
    with pytest.raises(ValueError, match="nombre"):
        threshold(real.vector(3), .1)
    for bad in (0, 1, 2):
        with pytest.raises(ValueError, match="entre"):
            threshold(real, bad)


def test_threshold_is_a_constant():
    x = normal(0, 1)
    s = threshold(x, 0.1)
    assert given(x, x > s).exact and prob(given(x, x > s) > s) == pytest.approx(1)
    assert (x + s).exact and (x + s).std() == pytest.approx(1)
    a, b = sample(1000, x, s, seed=0)
    assert np.ptp(b) == 0
    v = normal(0, 1).vector(4)
    assert (v - s).reduce("max").exact
    assert threshold(maximum(x, normal(0, 1)), .1).exact


@pytest.mark.parametrize("side", ["above", "below"])
def test_block(side):
    g = Graph({"variables": [{"name": "Pfa", "value": .01}],
               "nodes": [{"id": "x", "type": "normal", "name": "x"}, {"id": "s", "type": "threshold", "name": "s", "params": {"p": "Pfa", "side": side}},
                         {"id": "c", "type": "compare", "name": "c"}],
               "edges": [{"from": "x", "to": "s"}, {"from": "x", "to": "c", "port": 0}, {"from": "s", "to": "c", "port": 1}]})
    r = g.summaries()
    assert r["c"]["mean"] == pytest.approx(.01 if side == "above" else .99) and r["s"]["literal"]["lines"]
    scope = {}
    exec(g.to_python(), scope)
    assert scope["c"].mean() == pytest.approx(r["c"]["mean"])


def test_compare_tells_its_fixed_value():
    """Le Scope trace un seuil là où un bloc « Comparer » coupe."""
    from distgraph.graph import Graph

    def n(i, kind, **params):
        return {"id": i, "type": kind, "name": i, "params": params}

    data = {"variables": [{"name": "lim", "value": 3}],
            "nodes": [n("x", "normal"), n("y", "normal"), n("t", "threshold", p=.01), n("k", "compare", value="2*lim"), n("wired", "compare"), n("random", "compare"), n("equal", "compare", op="==", value=1)],
            "edges": [{"from": "x", "to": i, "port": 0} for i in ("t", "k", "wired", "random", "equal")]
            + [{"from": "t", "to": "wired", "port": 1}, {"from": "y", "to": "random", "port": 1}]}
    r = Graph(data).summaries()
    assert r["k"]["cut"] == 6 and abs(r["wired"]["cut"] - 2.326) < 1e-3
    assert "cut" not in r["random"] and "cut" not in r["equal"]
