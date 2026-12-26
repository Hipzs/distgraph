import pytest
from scipy import stats

from distgraph import (Graph, complex_normal, constant, constant_modulus, dependence, detect, die, discrete, exponential, from_scipy, given, maximum, minimum,
                       mixture, normal, student, threshold, uniform, where)
from distgraph.engine import evaluate, ExactSolver
from distgraph.nature import Nature

D, X, Z = die(), normal(), complex_normal(0, 1)


@pytest.mark.parametrize("rv, want", [
    (D, "discrete"), (X, "continuous"), (constant(3), "point"), (Z, "continuous"), (constant_modulus(1), "continuous"), (constant_modulus(1, 4), "discrete"),
    (from_scipy(stats.binom(5000, .5)), "discrete"), (die(6).vector(4), "discrete"), (normal().vector(4), "continuous"), (student(3), "continuous"),
    (D + X, "continuous"), (D + die(), "discrete"), (D * X, "continuous"), (discrete([0, 1], [.5, .5]) * X, "mixed"), (3 * X + 1, "continuous"),
    (X - X, "point"), (maximum(X, 0), "mixed"), (maximum(X, normal()), "continuous"), (minimum(D, X), "mixed"), (where(X > 0, X, 0), "mixed"),
    (X > 0, "discrete"), (X.apply("round"), "discrete"), (threshold(X, .1), "point"), (dependence(X, X + normal()), "point"), (detect(X, X + 2, .1), "discrete"),
    (exponential() * exponential() + normal(), "continuous"), (abs(constant_modulus(1, 4) + Z), "continuous"), (Z.abs2().repeat(3, "sum"), "continuous"),
    (D.repeat(4, "sum_top", 3), "discrete"), (given(X, X > 1), "continuous"), (normal().vector(3)[0], "continuous"),
    (maximum(X, 0) + X, "continuous"), (exponential() / D, "continuous"), (maximum(X * normal(), 0), "mixed"),
])
def test_nature(rv, want):
    solver = ExactSolver()
    law, = evaluate([rv], solver=solver, n_samples=20_000)
    assert not isinstance(law, ValueError), law
    assert Nature(solver)(rv, law) == want


def test_shown_in_the_graph():
    r = Graph({"nodes": [{"id": "a", "type": "die", "name": "a"}, {"id": "b", "type": "normal", "name": "b"}, {"id": "c", "type": "add", "name": "c"}],
               "edges": [{"from": "a", "to": "c", "port": 0}, {"from": "b", "to": "c", "port": 0}]}).summaries()
    assert [r[i]["nature"] for i in "abc"] == ["discrete", "continuous", "continuous"]


def test_no_hole_in_a_narrow_discrete_law():
    for rv in (from_scipy(stats.binom(5000, .5)), from_scipy(stats.binom(9000, .5)) , from_scipy(stats.poisson(9000))):
        p = evaluate([rv])[0].plot()
        y = p["y"]
        assert not p.get("atoms") and max(range(len(y)), key=y.__getitem__) == pytest.approx(len(y) / 2, rel=.12)
    # Une vraie masse à part reste signalée.
    p = evaluate([mixture(.4, 0, from_scipy(stats.binom(9000, .5)) + from_scipy(stats.poisson(9000)))])[0].plot()
    assert p["kind"] != "histogram" or [round(v) for v, _ in p["atoms"]] == [0]
