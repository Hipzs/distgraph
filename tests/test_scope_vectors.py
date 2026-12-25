"""Le Scope reçoit la loi de chaque élément d'un vecteur."""
import pytest

from distgraph.graph import Graph


def summaries(nodes, edges, **options):
    nodes = [{"id": i, "type": t, "name": i, "params": p} for i, t, p in nodes] + [{"id": "sc", "type": "scope", "name": "sc", "params": {}}]
    return Graph({"nodes": nodes, "edges": [{"from": a, "to": b, "port": p} for a, b, p in edges]}).summaries(**options)


def test_same_law_is_one_curve():
    r = summaries([("a", "normal", {"mu": 1, "sigma": 2, "dim": 5})], [("a", "sc", 0)])["a"]
    [e] = r["elements"]
    assert e["of"] == [1, 2, 3, 4, 5]
    assert (e["mean"], e["std"], e["median"]) == pytest.approx((1, 2, 1))
    assert e["plot"]["cdf"]


def test_only_when_wired_to_a_scope():
    assert "elements" not in summaries([("a", "normal", {"dim": 5})], [])["a"]


def test_gaussian_vector_with_different_means():
    from distgraph.laws import VectorNormal
    import numpy as np
    law = VectorNormal(np.array([0., 1, 1]), np.diag([1., 4, 4]), False)
    got = law.elements()
    assert [e["of"] for e in got] == [[1], [2, 3]]
    assert [e["std"] for e in got] == pytest.approx([1, 2])


def test_complex_and_simulated():
    import numpy as np
    from distgraph.laws import VectorNormal, VectorSamples
    [e] = VectorNormal(np.zeros(3, complex), np.eye(3), True).elements()
    assert e["median"] is None and e["plot"]["x"]
    x = np.random.default_rng(0).normal(size=(4000, 40)) + np.arange(40)
    got = VectorSamples(x).elements()
    assert len(got) == 12 and got[0]["of"] == [1] and got[-1]["of"] == [40]
    assert got[-1]["mean"] == pytest.approx(39, abs=.1)


def test_zero_variance_element():
    import numpy as np
    from distgraph.laws import VectorNormal
    assert VectorNormal(np.array([0., 3]), np.diag([1., 0]), False).elements()[1]["median"] == 3
