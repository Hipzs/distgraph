"""Maximum et minimum de deux lois normales liées : exacts, et conformes à des tirages."""
import numpy as np
import pytest

from distgraph import maximum, minimum, normal
from distgraph.graph import Graph

CASES = {"somme": lambda x, z: x + z, "double": lambda x, z: 2 * x + 1, "opposé": lambda x, z: 1 - 3 * x, "décalé": lambda x, z: x + 2, "reste": lambda x, z: x - .5 * z + 1}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("pick", [maximum, minimum])
def test_linked_normals_match_draws(name, pick):
    x, z = normal(0, 1), normal(0, 1)
    law = pick(x, CASES[name](x, z)).law()
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 400_000))
    drawn = (np.maximum if pick is maximum else np.minimum)(a, CASES[name](a, b))
    assert law.exact and law.mean == pytest.approx(drawn.mean(), abs=.015) and law.std == pytest.approx(drawn.std(), rel=.01)
    for v in np.quantile(drawn, [.05, .3, .5, .8, .99]):
        assert float(law.cdf(v)) == pytest.approx((drawn <= v).mean(), abs=.004)
        assert float(law.cdf(v) + law.sf(v)) == pytest.approx(1)


def result(second, kind="max", u=2):
    nodes = [("x", "normal", {"mu": 0, "sigma": "u"}), ("z", "normal", {"mu": 0, "sigma": "u"}), ("y", *second), ("m", kind, {})]
    wires = [("x", "y"), *([("z", "y")] if second[0] == "add" else []), ("x", "m"), ("y", "m")]
    return Graph({"nodes": [{"id": i, "type": t, "name": i, "params": p} for i, t, p in nodes], "edges": [{"from": a, "to": b, "port": 0} for a, b in wires],
                  "variables": [{"name": "u", "value": u}]}).summaries()["m"]


def test_formulas_keep_the_letters():
    r = result(("add", {}))
    assert r["exact"] and r["literal"]["lines"][0].startswith(r"f(x) = \frac{1}{2 u} \varphi\left(\frac{x}{u}\right) + ")
    assert r["expected"]["value"] == pytest.approx(r["mean"]) and r["spread"]["std"]["value"] == pytest.approx(r["std"], rel=1e-4)
    twice = result(("affine", {"a": "sqrt(2)", "b": 0}))
    assert twice["exact"] and [t.split(r",\;")[1] for t in twice["literal"]["lines"]] == [r" x \le 0", r" x \ge 0"]
