"""Comparer deux lois complexes : valeurs de référence par quadrature, accord exact / simulé."""
import json

import numpy as np
import pytest
from scipy import stats

import distgraph as dg
from distgraph.graph import Graph

Z = dg.complex_normal
PAIRS = {"décalées": ((0, 1), (1 + 1j, 1)), "échelles": ((0, 1), (0, 4)), "les deux": ((0, 1), (1j, 3))}


def density(z, mu, var):
    return np.exp(-abs(z - mu) ** 2 / var) / (np.pi * var)


def reference(p, q):
    t = np.linspace(-14, 14, 1401)
    z, cell = t[None] + 1j * t[:, None], (t[1] - t[0]) ** 2
    f, g = density(z, *p) * cell, density(z, *q) * cell
    order = np.argsort((np.log(f + 1e-300) - np.log(g + 1e-300)).ravel())
    x, y = np.cumsum(f.ravel()[order]), np.cumsum(g.ravel()[order])
    logs = -abs(z - p[0]) ** 2 / p[1] + abs(z - q[0]) ** 2 / q[1] + np.log(q[1] / p[1])
    return {"tv": abs(f - g).sum() / 2, "kl": (f * logs).sum(), "auc": np.trapezoid(y, x), "error": np.minimum(f, g).sum() / 2}


@pytest.mark.parametrize("name", PAIRS)
def test_against_quadrature(name):
    p, q = PAIRS[name]
    want, a, b = reference(p, q), Z(*p), Z(*q)
    for m in ("tv", "kl"):
        d = dg.law_distance(a, b, m)
        assert d.exact and d.mean() == pytest.approx(want[m], rel=2e-3)
        s = dg.law_distance(a, b, m, method="simulation")
        assert not s.exact and s.mean() == pytest.approx(want[m], abs=.02, rel=.08)
    r = dg.roc_area(a, b)
    assert r.exact and r.mean() == pytest.approx(want["auc"], abs=2e-3)
    assert r.detail[1]["error"] == pytest.approx(want["error"], abs=1e-3)
    assert dg.roc_area(a, b, method="simulation").mean() == pytest.approx(want["auc"], abs=.02)
    for z in (0, 1 + .5j, -1j):
        f, g = density(z, *p), density(z, *q)
        assert dg.likely_first(a, b, z).mean() == pytest.approx(f / (f + g), abs=1e-5)
        assert dg.likely_first(a, b, z, method="simulation").mean() == pytest.approx(f / (f + g), abs=.08)


def test_directional_distances():
    a, b = Z(0, 2), Z(3 + 4j, 2)
    assert dg.law_distance(a, b, "w1").mean() == pytest.approx(5)
    assert dg.law_distance(a, b, "ks").mean() == pytest.approx(2 * stats.norm.cdf(2.5) - 1, abs=1e-5)
    for m in ("w1", "ks"):
        assert dg.law_distance(a, b, m, method="simulation").mean() == pytest.approx(dg.law_distance(a, b, m).mean(), abs=.03)


def test_same_law():
    a, b = Z(1, 2), Z(1, 2)
    for m in ("ks", "tv", "w1", "kl"):
        assert dg.law_distance(a, b, m).mean() == pytest.approx(0, abs=1e-9)
        assert dg.law_distance(a, b, m, method="simulation").mean() == pytest.approx(0, abs=.04)
    assert dg.roc_area(a, b).mean() == pytest.approx(.5)
    assert dg.roc_area(a, b, method="simulation").mean() == pytest.approx(.5, abs=.01)


def test_signal_plus_noise():
    """Bruit seul contre signal de module constant : tout passe par |z|²."""
    noise, signal = Z(0, 1), dg.constant_modulus(2) + Z(0, 1)
    d = dg.roc_area(noise, signal)
    assert d.exact and d.detail[1]["by"] == "module"
    n = 1_000_000
    rng = np.random.default_rng(0)
    draw = lambda m: abs(m + (rng.normal(size=n) + 1j * rng.normal(size=n)) / 2 ** .5)
    assert d.mean() == pytest.approx((draw(2) > draw(0)).mean(), abs=2e-3)
    with pytest.raises(ValueError, match="infini"):
        dg.law_distance(dg.constant_modulus(2), noise, "kl").mean()
    ks = dg.law_distance(noise, signal, "ks")          # la projection du signal bruité n'a pas de forme exacte
    assert 0 < ks.mean() < 1 and not ks.exact


def test_symbols():
    """QPSK contre 8-PSK : la moitié des symboles sont communs."""
    a, b = dg.constant_modulus(1, 4), dg.constant_modulus(1, 8)
    assert dg.law_distance(a, b, "tv").mean() == pytest.approx(.5, abs=.02)


@pytest.mark.parametrize("part", ["abs", "real", "imag"])
def test_quantiles(part):
    r = dg.quantile_match(Z(0, 1), Z(0, 4), part)
    assert r.exact and r.mean() == pytest.approx(1) and r.detail[1]["slope"] == pytest.approx(2)


def test_power():
    a, b = Z(0, 1), Z(.5j, 1)
    r = dg.test_power(a, b, 30)
    s = dg.test_power(a, b, 30, method="simulation")
    assert r.exact and not s.exact and s.mean() == pytest.approx(r.mean(), abs=.03)
    assert s.detail[1]["need"] == pytest.approx(r.detail[1]["need"], rel=.2)
    for test in ("means", "ranks", "cdfs"):
        assert dg.test_power(a, Z(0, 1), 40, test=test, method="simulation").mean() < .065


def test_refuses_real_against_complex():
    with pytest.raises(ValueError, match="deux complexes"):
        dg.roc_area(Z(0, 1), dg.normal(0, 1))


@pytest.mark.parametrize("kind", ["distance", "roc", "qq", "likelihood", "power"])
@pytest.mark.parametrize("method", ["auto", "simulation"])
def test_block_and_exported_script(kind, method):
    params = {"method": method, **({"x": .5, "im": "m"} if kind == "likelihood" else {})}
    g = Graph({"variables": [{"name": "m", "value": .5}],
               "nodes": [{"id": "a", "type": "complex_normal", "name": "A", "params": {}}, {"id": "b", "type": "complex_normal", "name": "B", "params": {"re": "m"}},
                         {"id": "c", "type": kind, "name": "C", "params": params}],
               "edges": [{"from": "a", "to": "c", "port": 0}, {"from": "b", "to": "c", "port": 1}]})
    r = g.summaries(n_samples=20_000)["c"]
    assert "error" not in r, r
    assert r["exact"] == (method == "auto") and r["versus"]["complex"]
    assert bool(r["formula"]) == r["exact"]
    json.dumps(r, allow_nan=False)
    space = {}
    exec(g.to_python().split("print(")[0], space)
    assert space["c"].mean() == pytest.approx(r["mean"], abs=.06)
