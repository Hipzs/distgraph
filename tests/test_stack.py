"""Le bloc « Vecteur aléatoire » : plusieurs lois réunies en un vecteur."""
import numpy as np
import pytest

import distgraph as d


def close(rv, seed=1, tol=.02):
    """La loi exacte et les tirages disent la même chose."""
    law, x = rv.law(), rv.sample(200_000, seed=seed)
    assert law.exact
    assert np.allclose(law.mean, x.mean(0), atol=tol * 5) and np.allclose(law.std, x.std(0), atol=tol * 5)
    return law


def test_elements_keep_their_laws_and_order():
    a, b, c = d.uniform(5, 10), d.exponential(6), d.die(6)
    v = d.vector_of(a, b, c)
    law = close(v)
    assert v.dim == 3 and np.allclose(law.mean, [7.5, 6, 3.5]) and law.corr() == np.eye(3).tolist()
    assert v[1] is b and [e["of"] for e in law.elements()] == [[1], [2], [3]]
    assert np.allclose(law.bands()[1], [7.5, 6 * np.log(2), 3], atol=.51)


def test_vectors_are_laid_end_to_end():
    v = d.vector_of(d.uniform(0, 1), d.exponential(1).vector(3), d.normal(0, 1).vector(2))
    law = close(v)
    assert v.dim == 6 and [e["of"] for e in law.elements()] == [[1], [2, 3, 4], [5, 6]]
    x = d.exponential(1).vector(3)
    assert d.vector_of(x) is x


def test_gaussian_vector_keeps_correlations():
    a, b = d.normal(0, 1), d.normal(0, 1)
    law = close(d.vector_of(a, a + b, 3))
    assert np.allclose(law.cov, [[1, 1, 0], [1, 2, 0], [0, 0, 0]]) and law.mean[2] == 3


def test_shared_draw_is_never_taken_for_independent():
    a = d.exponential(1)
    v = d.vector_of(a, a * 2)
    assert not v.law().exact and v.law().corr()[0][1] == pytest.approx(1, abs=1e-3)
    assert v.reduce("sum").law().mean == pytest.approx(3, abs=.05)


def test_two_iid_vectors_are_not_one():
    """Deux vecteurs de lois différentes : le résumé doit voir les deux lois."""
    v = d.vector_of(d.uniform(0, 1).vector(2), d.uniform(10, 11).vector(2))
    assert v.reduce("max").law().mean == pytest.approx(10 + 2 / 3, abs=.01)
    assert (v * 2).reduce("max").law().mean == pytest.approx(20 + 4 / 3, abs=.02)
    assert (v * 2).reduce("sum").law().mean == pytest.approx(44, abs=.05)


@pytest.mark.parametrize("agg,k", [("sum", 1), ("mean", 1), ("max", 1), ("min", 1), ("kth_largest", 2), ("sum_top", 2), ("sum_bottom", 2)])
def test_summaries_match_draws(agg, k):
    v = d.vector_of(d.die(6), d.die(8), d.die(4))
    x = np.sort(v.sample(200_000, seed=3), axis=1)
    want = {"sum": x.sum(1), "mean": x.mean(1), "max": x[:, 2], "min": x[:, 0], "kth_largest": x[:, 1], "sum_top": x[:, 1:].sum(1), "sum_bottom": x[:, :2].sum(1)}[agg]
    law = v.reduce(agg, k).law()
    assert law.mean == pytest.approx(want.mean(), abs=.03) and law.std == pytest.approx(want.std(), abs=.03)
    assert law.exact or agg.startswith("sum_")


def test_functions_go_through():
    v = d.vector_of(d.uniform(0, 1), d.exponential(1))
    close(v.apply("sqrt"))
    assert (v.apply("sqrt")).reduce("max").law().exact
    assert not (v + d.exponential(1)).law().exact        # un tirage commun lie les éléments


def test_complex():
    law = close(d.vector_of(d.constant_modulus(1), d.complex_normal(2)))
    assert law.is_complex and law.bands().shape == (3, 2)
    assert d.vector_of(d.normal(0, 1), d.complex_normal(1)).law().is_complex
    assert d.vector_of(d.complex_normal(var=1), d.complex_normal(var=2)).reduce("sum").law().var == pytest.approx(3)


def test_formula_and_block():
    nodes = [{"id": "a", "type": "uniform", "name": "a", "x": 0, "y": 0, "params": {"b": "k"}}, {"id": "b", "type": "die", "name": "b", "x": 0, "y": 0, "params": {"dim": 2}},
             {"id": "v", "type": "stack", "name": "v", "x": 0, "y": 0, "params": {}}, {"id": "r", "type": "reduce", "name": "r", "x": 0, "y": 0, "params": {"agg": "element", "i": 2}}, {"id": "s", "type": "reduce", "name": "s", "x": 0, "y": 0, "params": {"agg": "sum"}}]
    g = d.Graph({"nodes": nodes, "edges": [{"from": "a", "to": "v", "port": 0}, {"from": "b", "to": "v", "port": 0}, {"from": "v", "to": "r", "port": 0}, {"from": "v", "to": "s", "port": 0}], "variables": [{"name": "k", "value": 4}]})
    out = g.summaries(n_samples=20_000)
    assert not any("error" in r for r in out.values()), out
    assert out["v"]["exact"] and out["v"]["dim"] == 3 and out["v"]["nature"] == "mixed" and out["v"]["formula"]
    assert out["r"]["mean"] == 3.5 and out["s"]["mean"] == pytest.approx(9, abs=.05)
    assert "vector_of(" in g.to_python("p.json")


def test_too_long():
    with pytest.raises(ValueError, match="Au plus"):
        d.vector_of(*[d.normal(0, 1).vector(256)] * 5)
