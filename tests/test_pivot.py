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
    (dg.uniform(0, 15), 10, r"X \mid C \sim \mathcal{U}\left(10,\, 15\right)"),
    (dg.exponential(6), 10, r"X \mid C \sim 10+\text{Exp}(\text{moyenne } 6)"),
    (dg.normal(10, 2), 11, r"X \mid C \sim \mathcal{N}\left(10,\, 4\right) \text{ restreinte à } x > 11"),
    (dg.from_scipy(stats.poisson(4)), 5, r"X \mid C \sim \mathcal{P}(4) \text{ restreinte à } x \ge 6"),
    (dg.die(), 3, r"P(X=x \mid C) = \frac{1}{3}")])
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
