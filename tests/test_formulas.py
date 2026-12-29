"""Les formules affichées doivent décrire le calcul réellement fait."""
import re

import numpy as np
import pytest
from scipy import special, stats

from distgraph import (complex_normal, complex_normal_vector, constant_modulus, die, exponential, from_scipy, gamma, maximum,
                       minimum, normal, normal_vector)


@pytest.mark.parametrize("rv, parts", [
    (normal(1, 2), [r"\mathcal{N}\left(1,\, 4\right)", r"\frac{\left(x-1\right)^2}{8}"]),
    (complex_normal(0, 2), [r"\mathcal{CN}\left(0,\, 2\right)", r"\frac{|z|^2}{2}"]),
    (complex_normal(0, 2).abs2(), ["Exp", r"\frac{1}{2} e^{-\frac{x}{2}}"]),
    (abs(complex_normal(0, 1)), ["Rayleigh", "2x e^{-x^2}"]),
    (abs(complex_normal(3j, 1)), ["Rice", r"|\mu| = 3"]),
    (normal(1, 1) + normal(2, 1), [r"\mathcal{N}\left(3,\, 2\right)"]),
    (die() + die(), ["x+y=z", r"\frac{1}{6}"]),
    (exponential(2).repeat(8, "kth_largest", 4), [r"\sum_{j=0}^{3} \binom{8}{j}", r"1-e^{-\frac{x}{2}}"]),
    (complex_normal_vector(0, np.eye(8)).abs2().reduce("max"), ["F_X(x)^{8}", "1-e^{-x}"]),
    (minimum(normal(), exponential()), [r"1-\prod_{i=1}^{2}", r"\Phi\left(x\right)"]),
    (normal_vector(0, np.diag([1, 4])).reduce("max"), [r"\prod_{i=1}^{2} F_i(x)", r"\frac{x}{2}"]),
    (from_scipy(stats.binom(10, 0.5)), [r"\binom{10}{x} 0{,}5^x"]),
])
def test_formula(rv, parts):
    text = "\n".join(rv.formula())
    for p in parts:
        assert p in text


def test_shared_draw_uses_conditioning_formula():
    x = die()
    assert r"\mid S=s" in (x + maximum(x, die())).formula()[0]


def test_no_formula_when_simulated():
    x = exponential()
    assert (x * exponential() + x).formula() is None
    assert (x * exponential()).formula()[0].startswith("f_Z(z) = ")


def latex_value(text, env):
    """Évalue le LaTeX des densités : multiplication implicite, \\frac, \\sqrt, puissances."""
    toks = re.findall(r"\\[A-Za-z]+|\\.|\d+(?:\.\d+)?|\S", text.replace("{,}", "."))
    toks = [t for t in toks if t not in (r"\left", r"\right")] + ["fin"]
    pos = 0

    def take():
        nonlocal pos
        pos += 1
        return toks[pos - 1]

    def total():
        out = -product() if toks[pos] == "-" and take() else product()
        while toks[pos] in "+-":
            out += product() if take() == "+" else -product()
        return out

    def product():
        out = power()
        while toks[pos] not in ("+", "-", ")", "}", "fin"):
            if toks[pos] == r"\cdot":
                take()
            out *= power()
        return out

    def power():
        base = atom()
        if toks[pos] == "^":
            take()
            base = base ** atom()
        return base

    def group(close):
        out = total()
        assert take() == close
        return out

    def atom():
        t = take()
        if t in "({":
            return group(")" if t == "(" else "}")
        if t == r"\frac":
            return atom() / atom()
        if t in (r"\sqrt", r"\Gamma", r"\ln"):
            return {r"\sqrt": np.sqrt, r"\Gamma": special.gamma, r"\ln": np.log}[t](atom())
        if t == "I":
            assert take() + take() == "_0"
            return special.i0(atom())
        return env[t] if t in env else float(t)

    out = total()
    assert toks[pos] == "fin"
    return out


@pytest.mark.parametrize("rv", [
    normal(1, 2), exponential(3), complex_normal(0, 2).abs2(), abs(complex_normal(0, 3)),
    abs(complex_normal(2, 3)), complex_normal(2, 3).abs2(), from_scipy(stats.beta(2, 5)),
    from_scipy(stats.uniform(1, 4)), constant_modulus(2).real(), normal(0.3, 0.7).apply("exp"), exponential(2).repeat(3),
])
def test_displayed_density_matches_the_law(rv):
    line = rv.formula()[1].split("=", 1)[1].split(r",\;")[0]
    x = float(rv.quantile(0.4))
    env = {"x": x, "e": np.e, r"\pi": np.pi}
    if r"\mu" in line:
        m, v = rv.law().family[1]
        line = line.replace(r"\sigma^2", "s").replace(r"|\mu|", "m")
        env |= {"m": m, "s": v}
    elif rv.law().family and rv.law().family[0] == "ncx2":
        _, energy, v = rv.law().family[1]
        line = line.replace(r"\sigma^2", "s").replace("I_{0}", "I_0")
        env |= {"E": energy, "s": v}
    h = 1e-4 * rv.std()
    slope = float(rv.cdf(x + h) - rv.cdf(x - h)) / (2 * h)
    assert latex_value(line, env) == pytest.approx(slope, rel=2e-3)


@pytest.mark.parametrize("rv", [
    normal(1.5, 2), exponential(3), gamma(2.5, 2), abs(complex_normal(0, 3)), complex_normal(2, 3).abs2(),
    from_scipy(stats.beta(2, 5)), from_scipy(stats.uniform(-4, 3)), from_scipy(stats.binom(10, 0.3)),
    normal(0.3, 0.7).apply("exp"), constant_modulus(2).abs2(), constant_modulus(2).real(),
])
def test_displayed_expectation_matches_the_law(rv):
    """La partie chiffrée de la formule redonne la valeur calculée."""
    parts = re.split(r" = | \\approx ", rv.mean_formula())
    numeric = [p for p in parts[1:] if not re.search(r"\\(mu|sigma|theta|alpha|beta|lambda)|[abknp]\b", p)]
    assert numeric
    for p in numeric:
        assert latex_value(p, {"e": np.e, r"\pi": np.pi}) == pytest.approx(rv.mean(), rel=1e-3, abs=1e-9)


def test_expectation_of_operations():
    x = die()
    assert rv_has(x + maximum(x, die()), "E[X] + E[Y]", r"\approx 7{,}972")
    assert rv_has(exponential(2).repeat(8, "kth_largest", 4), r"\theta \sum_{j=4}^{8}", r"\approx 1{,}769")
    u = from_scipy(stats.uniform(1, 2)).repeat(4, "kth_largest", 1)
    assert rv_has(u, r"a+(b-a) \frac{4}{5}", "= 2{,}6") and u.mean() == pytest.approx(2.6)
    assert rv_has(complex_normal(1 - 2j, 1), r"E[Z] = \mu = 1-2i")
    assert rv_has(die() > 3, "P(A > B)", "= 0{,}5")
    assert rv_has(exponential().apply("exp"), "infinie")
    y = exponential()
    assert (y * exponential() + y).mean_formula() is None and rv_has(y * exponential(), "E[X] \\, E[Y]", "= 1")


def rv_has(rv, *parts):
    return all(p in rv.mean_formula() for p in parts)
