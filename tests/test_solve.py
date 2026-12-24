"""Recherche de la valeur d'une variable."""
import json

import numpy as np
import pytest
from scipy import stats

from distgraph import api
from distgraph.graph import Graph
from distgraph.solve import search, solve


def n(i, t, **p):
    return {"id": i, "type": t, "name": i, "params": p}


def project(nodes, edges, **variables):
    return Graph({"variables": [{"name": k, "value": v} for k, v in variables.items()], "nodes": nodes,
                  "edges": [{"from": a, "to": b, "port": p} for a, b, p in edges]})


WIRES = [("s", "r", 0), ("w", "r", 0), ("r", "h1", 0), ("w", "h0", 0), ("h0", "d", 0), ("h1", "d", 1)]


def radar(signal, **variables):
    return project([signal, n("w", "complex_normal", var="sigma^2"), n("r", "add"), n("h1", "apply", f="abs2"),
                    n("h0", "apply", f="abs2"), n("d", "detect", pfa="Pfa")], WIRES, sigma=2, Pfa=1e-3, **variables)


@pytest.mark.parametrize("start", [-10, 0, 6, 40])
def test_snr_of_a_steady_target(start):
    g = radar(n("s", "modulus", radius="sigma*10^(snr/20)"), snr=start)
    r = solve(g, "d", "snr", 0.9)
    s = 10 ** (r["value"] / 10)
    assert r["exact"] and r["mean"] == pytest.approx(0.9)
    assert stats.ncx2(2, 2 * s).sf(-2 * np.log(1e-3)) == pytest.approx(0.9)
    assert len(r["points"]) > 20 and r["formula"] == []
    assert g.solve("d", "snr", 0.9) == r["value"]


def test_fluctuating_target_has_a_formula():
    g = radar(n("s", "complex_normal", var="sigma^2*10^(snr/10)"), snr=5)
    r = solve(g, "d", "snr", 0.9)
    assert r["value"] == pytest.approx(10 * np.log10(np.log(1e-3) / np.log(0.9) - 1))
    assert r["formula"][0].startswith(r"\text{snr} = ") and r"\log_{10}" in r["formula"][0] and r"P_{\text{D}}" in r["formula"][0]
    g = radar(n("s", "complex_normal", var="A^2"), A=1)
    r = solve(g, "d", "A", 0.9)
    assert r["value"] == pytest.approx(2 * np.sqrt(np.log(1e-3) / np.log(0.9) - 1)) and r["formula"][0].startswith("A = ")


def gaussian(**variables):
    return project([n("w", "normal", sigma="sigma", dim="n"), n("m", "reduce", agg="max"), n("t", "threshold", p="Pfa"),
                    n("x", "normal", mu="A", sigma="sigma"), n("c", "compare")],
                   [("w", "m", 0), ("m", "t", 0), ("x", "c", 0), ("t", "c", 1)],
                   **{"sigma": 1, "n": 16, "Pfa": 1e-3, "A": 3, **variables})


def test_amplitude_and_other_variables():
    s = stats.norm.ppf(.999 ** (1 / 16))
    r = solve(gaussian(), "c", "A", 0.9)
    assert r["value"] == pytest.approx(s + stats.norm.ppf(.9)) and "voulue" in r["formula"][0]
    r = solve(gaussian(), "c", "Pfa", 0.5)
    assert r["mean"] == pytest.approx(0.5) and 0 < r["value"] < 1
    r = solve(gaussian(A=4), "c", "n", 0.45)       # entier : le plus grand n qui garde Pd >= 0,45
    assert r["whole"] and r["value"] == int(r["value"]) and r["mean"] >= 0.45
    g = gaussian(A=4, n=r["value"] + 1)
    assert g.variable("c").mean() < 0.45
    r = solve(gaussian(), "x", "A", 7)            # n'importe quelle espérance
    assert r["value"] == pytest.approx(7)


def test_refusals():
    g = gaussian()
    for args, text in ((("c", "A", 1.5), "Aucune solution"), (("m", "A", 2), "ne change pas"), (("c", "B", .5), "inconnue"),
                       (("w", "A", 1), "nombre réel"), (("c", "A", float("nan")), "attendu")):
        with pytest.raises(ValueError, match=text):
            solve(g, *args)
    with pytest.raises(ValueError, match="Aucune solution"):
        solve(radar(n("s", "modulus", radius="sigma*10^(snr/20)"), snr=6), "d", "snr", 1.2)
    with pytest.raises(ValueError, match="trop longue"):
        solve(g, "c", "A", .9, budget=0)


def test_simulated():
    g = project([n("a", "exponential", mean="m"), n("b", "exponential"), n("p", "mul"), n("c", "compare", value=2)],
                [("a", "p", 0), ("b", "p", 0), ("p", "c", 0)], m=1)
    r = solve(g, "c", "m", 0.5)
    assert not r["exact"] and r["mean"] == pytest.approx(0.5, abs=1e-3) and r["points"] == []
    from scipy.special import k1
    q = 2 * np.sqrt(2 / r["value"])
    assert q * k1(q) == pytest.approx(0.5, abs=0.01)


def test_search_prefers_nearest_and_same_sign():
    f = lambda v: (v * v, True)
    assert search(f, 1, 9)["value"] == pytest.approx(3) and search(f, -1, 9)["value"] == pytest.approx(-3)
    assert search(lambda v: (-v, True), 5, 4)["value"] == pytest.approx(-4)
    assert search(f, 2, 4)["value"] == 2


def test_bracket_near_a_forbidden_value():
    def f(v):
        if v > 10:
            raise ValueError
        return v, True
    assert search(f, 4, 9.9)["value"] == pytest.approx(9.9)


def test_api():
    g = gaussian()
    out = json.loads(api.handle_json("/api/solve", json.dumps({"graph": g.data, "node": "c", "variable": "A", "target": 0.9})))
    assert out["ok"]["mean"] == pytest.approx(0.9)
    out = json.loads(api.handle_json("/api/solve", json.dumps({"graph": g.data, "node": "c", "variable": "A", "target": 2})))
    assert "Aucune" in out["error"]
