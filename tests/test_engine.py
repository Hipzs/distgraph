from itertools import product as cartesian

import numpy as np
import pytest
from scipy import stats

from distgraph import (constant, die, discrete, from_scipy, kth_largest, kth_smallest, maximum,
                       minimum, mixture, normal, prob, total, where)


def brute(n, f, sides=6):
    r = [f(*c) for c in cartesian(range(1, sides + 1), repeat=n)]
    return np.mean(r), np.std(r)


def check(rv, n, f, sides=6):
    assert rv.exact
    assert (rv.mean(), rv.std()) == pytest.approx(brute(n, f, sides))


def close_to_simulation(rv, n=400_000):
    """La répartition exacte doit coller à une simulation indépendante."""
    assert rv.exact
    s = np.sort(rv.sample(n, seed=1))
    q = np.quantile(s, np.linspace(0.02, 0.98, 25)) + 1e-9
    assert np.abs(rv.cdf(q) - np.searchsorted(s, q, side="right") / n).max() < 0.005


def test_independent_dice():
    a, b, c = die(), die(), die()
    check(maximum(a, b), 2, max)
    check(minimum(a, b, c), 3, min)
    check(kth_largest(2, a, b, c), 3, lambda *x: sorted(x)[1])
    check(a * b - c, 3, lambda x, y, z: x * y - z)
    check(a / b, 2, lambda x, y: x / y)


def test_shared_draw_vs_fresh():
    x, y = die(), die()
    check(x + maximum(x, y), 2, lambda a, b: a + max(a, b))
    check(x + x, 1, lambda a: 2 * a)
    check(x + x.fresh(), 2, lambda a, b: a + b)
    assert (x - x).std() == 0


def test_shared_subtotal_is_conditioned_as_a_whole():
    s = total(*[die() for _ in range(12)])     # 6^12 cas si on énumérait les dés
    r = maximum(s, 42) + s
    assert r.exact
    v, p = s.law().values, s.law().probs
    assert r.mean() == pytest.approx(((np.maximum(v, 42) + v) * p).sum())


def test_repeat():
    d = die()
    check(d.repeat(4, "sum_top", 3), 4, lambda *x: sum(sorted(x)[1:]))
    check(d.repeat(4, "sum_bottom", 2), 4, lambda *x: sum(sorted(x)[:2]))
    check(d.repeat(5, "kth_largest", 4), 5, lambda *x: sorted(x)[1])
    check(d.repeat(3, "kth_smallest", 1), 3, min)
    check(d.repeat(3, "mean"), 3, lambda *x: sum(x) / 3)
    assert d.repeat(100).mean() == pytest.approx(350)


def test_conditions():
    a, b = die(), die()
    assert prob(a > b) == pytest.approx(15 / 36)
    assert prob(a.eq(b)) == pytest.approx(1 / 6)
    check(where(a > 3, a, b), 2, lambda x, y: x if x > 3 else y)
    assert mixture(0.25, constant(4), constant(0)).mean() == pytest.approx(1)


def test_continuous_exact():
    u = [from_scipy(stats.uniform()) for _ in range(5)]
    m = kth_largest(4, *u)                     # 4e plus grand de 5 : Beta(2, 4)
    assert m.exact and m.mean() == pytest.approx(1 / 3) and m.std() == pytest.approx(stats.beta(2, 4).std())
    assert u[0].repeat(5, "kth_largest", 4).mean() == pytest.approx(1 / 3)
    assert kth_smallest(2, *u).quantile(0.5) == pytest.approx(stats.beta(2, 4).ppf(0.5))
    s = normal(1, 3) + normal(2, 4) + 10
    assert s.exact and (s.mean(), s.std()) == pytest.approx((13, 5))
    assert prob(normal(1, 3) > normal(1, 4)) == pytest.approx(0.5)
    assert normal(0, 0.5).apply("exp").std() == pytest.approx(stats.lognorm(0.5).std(), rel=1e-5)


@pytest.mark.parametrize("make", [
    lambda: die() + normal(0, 0.4),
    lambda: normal(1, 2).apply("abs"),
    lambda: normal(1, 2).apply("square"),
    lambda: from_scipy(stats.gamma(2)).apply("sqrt"),
    lambda: from_scipy(stats.expon()).apply("log"),
    lambda: maximum(normal(), from_scipy(stats.expon()), normal(1)),
    lambda: mixture(0.3, normal(5), normal(0)) * -2 + 1,
    lambda: normal(3, 1) / discrete([1, -2]),
    lambda: 5 - from_scipy(stats.gamma(2)),
])
def test_continuous_matches_simulation(make):
    close_to_simulation(make())


def test_simulation_fallback():
    x = from_scipy(stats.expon())
    r = x + maximum(x, 1)          # entrées liées : découpage en cases
    assert r.exact and r.mean() == pytest.approx(2 + np.exp(-1), abs=0.002)
    r = sum((x * normal(1, 1) for _ in range(3)), x)          # quatre tirages de départ : simulé
    assert not r.exact and r.mean() == pytest.approx(4, abs=0.05)


def test_mixed_law_separates_point_masses():
    plot = maximum(normal(), 0).law().plot()
    assert plot["kind"] == "histogram" and [a[0] for a in plot["atoms"]] == [0]
    assert plot["atoms"][0][1] == pytest.approx(0.5, abs=0.01)


def test_undefined_moment_is_not_invented():
    assert np.isnan(from_scipy(stats.expon()).apply("exp").mean())


def test_errors():
    with pytest.raises(ValueError, match="zéro"):
        (die() / discrete([0, 1])).mean()
    with pytest.raises(ValueError):
        kth_largest(3, die(), die())
    with pytest.raises(ValueError):
        normal().apply("log").mean()
    with pytest.raises(TypeError):
        bool(die() > 3)
