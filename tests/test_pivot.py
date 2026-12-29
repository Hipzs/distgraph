"""Lois conditionnelles et quotients trouvés par une seule intégrale : comparés à une simulation ou à une forme connue."""
import numpy as np
import pytest
from scipy import stats

import distgraph as dg
from distgraph.engine import given, maximum

RNG = np.random.default_rng(7)
N = 400_000
A, B, E, U = RNG.normal(size=N), RNG.normal(1, 2, N), RNG.exponential(2, N), RNG.uniform(50, 100, N)


def a(): return dg.normal(0, 1)


def close(rv, seen):
    """Exact, et partout à moins de cinq erreurs types de la simulation."""
    assert rv.exact
    at = np.quantile(seen, np.linspace(.02, .98, 25))
    assert np.abs(rv.cdf(at) - (seen[:, None] <= at).mean(axis=0)).max() < 2.5 / len(seen) ** .5
    assert np.allclose(rv.cdf(rv.quantile(np.array([.01, .3, .8, .99]))), [.01, .3, .8, .99], atol=1e-6)


def test_condition_on_something_else_than_x():
    x, y, e = a(), dg.normal(1, 2), dg.exponential(2)
    close(given(x, x > y), A[A > B])
    close(given(x, x + e > 1), A[A + E > 1])
    close(given(x + e, x > 1), (A + E)[A > 1])
    close(given(maximum(x, y), x > 1), np.maximum(A, B)[A > 1])
    close(given(x.apply("square"), x > 1), A[A > 1] ** 2)
    assert dg.prob(given(x + e > 3, x > 1)) == pytest.approx((A + E > 3)[A > 1].mean(), abs=.01)


def test_same_answer_as_the_closed_form():
    x, y = a(), dg.normal(1, 2)
    exact = -1 / 5 ** .5, stats.norm.pdf(1 / 5 ** .5) / stats.norm.sf(1 / 5 ** .5)          # X sachant X > Y, deux normales
    assert given(x, x > y).mean() == pytest.approx(exact[1] / 5 ** .5, abs=1e-6)
    assert given(x, abs(x) > 1).mean() == 0
    assert given(x, x > 7).mean() == pytest.approx(stats.truncnorm(7, np.inf).mean(), rel=1e-6)


@pytest.mark.parametrize("law, limit, start", [
    (dg.uniform(0, 15), 10, r"X \mid X > 10 \sim \mathcal{U}\left(10,\, 15\right)"),
    (dg.exponential(6), 10, r"X \mid X > 10 \sim 10+\text{Exp}(\text{moyenne } 6)"),
    (dg.normal(10, 2), 11, r"f(x \mid X > 11) = \frac{1}{0{,}3085 \cdot \sqrt{8\pi}} e^{-\frac{\left(x-10\right)^2}{8}},\; x > 11"),
    (dg.from_scipy(stats.poisson(4)), 5, r"P(X=x \mid X > 5) = \frac{1}{0{,}2149} \cdot \frac{4^x}{x!} e^{-4},\; x \ge 6"),
    (dg.die(), 3, r"P(X=x \mid X > 3) = \frac{1}{3}")])
def test_the_law_itself_is_written(law, limit, start):
    assert given(law, law > limit).formula()[0].startswith(start)


def test_dividing_by_a_continuous_law():
    v = dg.uniform(50, 100)
    t = 100 / v
    assert t.exact and t.mean() == pytest.approx(2 * np.log(2)) and t.cdf(1.25) == pytest.approx(2 - 100 / 1.25 / 50)
    close(v / dg.uniform(1, 2), U / RNG.uniform(1, 2, N))
    close(dg.normal(1, 2) / dg.exponential(2), B / E)
    close(1 / a(), 1 / A)
    close(dg.normal(1, 2) / dg.normal(3, 1), B / RNG.normal(3, 1, N))
    assert (a() / a()).cdf(1) == pytest.approx(.75)
    assert dg.exponential(1).__truediv__(dg.exponential(1)).cdf(3) == pytest.approx(.75)


def test_the_density_given_another_variable():
    x, y = a(), dg.normal(1, 2)
    assert given(x, x > y).formula()[0].endswith(r"\Phi\left(\frac{x-1}{2}\right)")
    assert (100 / dg.uniform(50, 100)).formula()[0] == r"f_Y(y) = \frac{2}{y^2},\; 1 \le y \le 2"


def test_written_densities_are_the_right_ones():
    """Chaque densité écrite est relue et comparée à la pente de la répartition."""
    from distgraph.formulas import density
    for rv, at in [(dg.weibull(1.5, 2), 1.3), (dg.weibull(2, 1), .7), (dg.student(3, 1, 2), 2.), (dg.extreme_law(1, 2, .2), 3.), (dg.extreme_law(0, 1, 0), 1.),
                   (dg.expert_law(1, 2, 5), 2.5), (dg.gamma(3, 2), 4.), (dg.normal(1, 2), 2.), (dg.uniform(0, 4), 1.), (dg.exponential(3), 2.), (dg.nakagami(2, 1), .8)]:
        text = density(rv.law())[0]
        assert _read(text, at) == pytest.approx((rv.cdf(at + 1e-4) - rv.cdf(at - 1e-4)) / 2e-4, rel=2e-3), text


def _read(text, x):
    import re
    import sympy as sp
    group = r"\{((?:[^{}]|\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\})*)\}"
    t = text.replace("{,}", ".").replace(r"\left", "").replace(r"\right", "").replace(r"\cdot", "*")
    while r"\frac" in t:
        t = re.sub(r"\\frac" + group + group, r"((\1)/(\2))", t, count=1)
    while r"\sqrt" in t:
        t = re.sub(r"\\sqrt" + group, r"sqrt(\1)", t, count=1)
    t = t.replace(r"\Gamma", "gamma").replace(r"\pi", " pi ").replace("{", "(").replace("}", ")").replace("^", "**")
    t = re.sub(r"(?<![a-z])e\*\*", " E**", t)
    from sympy.parsing.sympy_parser import implicit_multiplication, parse_expr, standard_transformations
    return float(parse_expr(t, {"x": sp.Float(x)}, (*standard_transformations, implicit_multiplication)))


def test_sums_and_products_without_a_known_rule():
    x, y, e = a(), dg.normal(1, 2), dg.exponential(2)
    u, w = dg.uniform(50, 100), dg.weibull(1.5, 1)
    close(x + e, A + E)
    close(dg.uniform(5, 10) + dg.exponential(6) + dg.normal(20, 3), (U / 10) + 3 * E + 20 + 3 * A)
    close(x * y, A * B)
    close(y * e, B * E)
    close(w.repeat(30, "mean"), RNG.weibull(1.5, (N // 4, 30)).mean(axis=1))
    t = x + e
    assert t.mean() == pytest.approx(2) and t.std() == pytest.approx(5 ** .5)
    at = np.array([-2., 0, 1, 4, 9])
    assert t.cdf(at) == pytest.approx(stats.exponnorm(2).cdf(at), abs=1e-5)
    assert (dg.student(1) + dg.student(1)).cdf(2.) == pytest.approx(.75, abs=1e-5)
    assert (x * a()).cdf(0) == pytest.approx(.5, abs=1e-6)


def test_the_coefficient_is_always_written():
    """a·X + b : « a » se lit dans la formule, quelle que soit la loi, et avec sa lettre quand c'est une variable."""
    assert (3 * dg.uniform(0, 1) + 1).formula()[0] == r"Y = 3 X + 1 \sim \mathcal{U}\left(1,\, 4\right)"
    for law in (dg.exponential(2), dg.weibull(1.5, 1), dg.die(), dg.normal(1, 2)):
        assert (3 * law + 1).formula()[0].startswith("Y = 3 X + 1")
        assert (3 * law + 1).mean_formula().startswith("E[Y] = 3 E[X] + 1")
    x = dg.weibull(1.5, 1)
    assert [(v.formula()[0]) for v in (x - 3, 5 - 2 * x, x / 4, -x, -2 * x - 1)] == \
        ["Y = X - 3", "Y = 5 - 2 X", r"Y = \frac{X}{4}", "Y = -X", "Y = -2 X - 1"]
    k = dg.variable("k", 3)
    assert (k * dg.uniform(0, 1) + 1).literal_formula()[0] == r"Y = k X + 1 \sim \mathcal{U}\left(1,\, k + 1\right)"
    assert (k * x + 1).literal_formula()[0] == "Y = k X + 1"
