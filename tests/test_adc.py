"""Saturation et quantification, contre des tirages et des formules connues."""
import json

import numpy as np
import pytest
from scipy import integrate, stats

from distgraph import Graph, complex_normal, constant_modulus, discrete, exponential, normal, sample, uniform
from distgraph.adc import convert, report


def test_levels():
    x = np.array([-9, -1, -.51, -.5, 0, .2, .5, 1, 9])
    assert convert(x, 1, 2).tolist() == [-.75, -.75, -.75, -.25, .25, .25, .75, .75, .75]
    assert convert(x, 1, 1).tolist() == [-.5] * 4 + [.5] * 5
    assert convert(np.array([3 - 4j]), 1).tolist() == [1 - 1j]


@pytest.mark.parametrize("x", [normal(.3, 1), exponential(1), uniform(-1, 2), discrete([-3, 0, .5, 1], [.1, .4, .3, .2])])
@pytest.mark.parametrize("bits", [1, 3, 8])
def test_exact_law_matches_draws(x, bits):
    y = x.convert(1.5, bits)
    assert y.exact
    a, b = sample(200_000, x, y, seed=1)
    values, n = np.unique(np.round(b, 10), return_counts=True)
    law = y.law()
    p = np.array([law.probs[np.isclose(law.values, v)].sum() for v in values])
    assert np.abs(p - n / n.sum()).max() < .006 and p.sum() == pytest.approx(1, abs=1e-3)
    r = report(x.law(), 1.5, bits)
    assert r["error"] == pytest.approx(np.sqrt(np.mean((a - b) ** 2)), rel=.02)
    assert r["clipped"] == pytest.approx(np.mean(np.abs(a) > 1.5), abs=.005)


@pytest.mark.parametrize("full, bits", [(1, None), (2, 4), (4, 8), (3, 14)])
def test_error_against_integral(full, bits):
    f = lambda x: (float(convert(np.array(x), full, bits)) - x) ** 2 * stats.norm.pdf(x)
    edges = np.linspace(-full, full, 2 ** min(bits or 1, 8) + 1)
    if bits == 14:          # tranches trop fines pour l'intégrer ainsi : Δ²/12 dans la plage, le reste au-delà
        d = 2 * full / 2 ** bits
        inside = d * d / 12 * (1 - 2 * stats.norm.sf(full))
    else:
        inside = sum(integrate.quad(f, a + 1e-9, b - 1e-9)[0] for a, b in zip(edges, edges[1:]))
    beyond = 2 * integrate.quad(f, full, 12, points=[full + 1, full + 3])[0]
    assert report(normal().law(), full, bits)["error"] ** 2 == pytest.approx(inside + beyond, rel=1e-4)


def test_known_best_scale():
    """Gaussienne : le meilleur convertisseur uniforme à 3 bits perd 14,27 dB (Max, 1960), avec un pas de 0,586."""
    r = report(normal().law(), .586 * 4, 3)
    assert r["ratio"] == pytest.approx(14.27, abs=.02)
    assert max(r["scales"][1]) == pytest.approx(14.27, abs=.1) and r["best"] == pytest.approx(2.34, rel=.1)
    assert report(uniform(-1, 1).law(), 1, 8)["ratio"] == pytest.approx(20 * np.log10(2 ** 8), abs=1e-6)


def test_complex():
    z = complex_normal(0, 2)
    y = z.convert(2, 3)
    assert y.is_complex and not y.exact and y.real().exact and y.imag().exact
    r = report(z.law(), 2, 3)
    a, b = sample(200_000, z, y, seed=2)
    assert r["error"] == pytest.approx(np.sqrt(np.mean(np.abs(a - b) ** 2)), rel=.01) and r["complex"]
    assert report(constant_modulus(1).law(), 1, 4)["ratio"] > 15


def test_clip():
    y = normal().convert(1)
    assert not y.exact and uniform(0, 1).convert(1).exact
    assert (y >= 1).mean() == pytest.approx(stats.norm.sf(1), abs=.004)
    assert normal().vector(4).convert(1, 3).law().dim == 4


@pytest.mark.parametrize("params", [{}, {"mode": "clip"}, {"bits": 16, "full": "A"}])
def test_block(params):
    g = {"variables": [{"name": "A", "value": 4}], "nodes": [{"id": "x", "type": "normal", "name": "x"}, {"id": "z", "type": "complex_normal", "name": "z"}, *({"id": i, "type": "convert", "name": i, "params": params} for i in ("y", "w", "v")),
         {"id": "vec", "type": "vector", "name": "vec"}], "edges": [{"from": a, "to": b, "port": 0} for a, b in (("x", "y"), ("z", "w"), ("vec", "v"))]}
    r = Graph(g).summaries()
    json.dumps(r, allow_nan=False)
    assert not [v["error"] for v in r.values() if "error" in v]
    assert r["y"]["nature"] == ("mixed" if params.get("mode") else "discrete") and r["y"]["adc"]["error"] > 0 and "adc" not in r["v"]
    exec(Graph(g).to_python(), {})


def test_refusals():
    for bad in ((0, 3), (1, 0), (1, 17), (1, 2.5)):
        with pytest.raises(ValueError):
            normal().convert(*bad)
