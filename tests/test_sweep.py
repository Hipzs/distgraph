import json

import pytest

from distgraph import api
from distgraph.graph import Graph
from distgraph.sweep import sweep


def test_detection_against_snr():
    g = Graph(api.SNR_EXAMPLE)
    rows = sweep(g, ["n6"], [{"SNR": s} for s in range(-10, 21)], budget=30)
    pd = [r["n6"]["mean"] for r in rows]
    assert len(pd) == 31 and pd == sorted(pd) and pd[0] < .01 and pd[-1] > .999
    assert all(r["n6"]["exact"] for r in rows)
    assert pd[20] == pytest.approx(Graph(api.SNR_EXAMPLE)["Détection"].mean())      # SNR = 10, la valeur du projet
    easier = sweep(g, ["n6"], [{"SNR": 8, "Pfa": .1}], budget=30)[0]["n6"]["mean"]
    assert easier > pd[18]


def test_partial_answer_and_errors():
    g = Graph(api.SNR_EXAMPLE)
    assert len(sweep(g, ["n6"], [{"SNR": s} for s in range(30)], budget=0)) == 1
    bad = sweep(g, ["n6", "n3"], [{"Pfa": 3}, {"Pfa": .01}], budget=30)
    assert "error" in bad[0]["n6"] and bad[1]["n6"]["mean"] > 0 and "module" in bad[1]["n3"]["error"]
    with pytest.raises(ValueError, match="inconnue"):
        sweep(g, ["n6"], [{"x": 1}])


def test_simulated_point_has_an_error_bar():
    g = Graph({"variables": [{"name": "m", "value": 1}], "nodes": [
        {"id": "a", "type": "normal", "name": "a", "params": {"mu": "m"}}, {"id": "b", "type": "normal", "name": "b", "params": {}},
        {"id": "p", "type": "power", "name": "p", "params": {"test": "ranks"}}],
        "edges": [{"from": "a", "to": "p", "port": 0}, {"from": "b", "to": "p", "port": 1}]})
    lo, hi = (r["p"] for r in sweep(g, ["p"], [{"m": .2}, {"m": .8}], budget=30))
    assert not lo["exact"] and 0 < lo["err"] < .02 and lo["mean"] < hi["mean"]
    json.dumps([lo, hi], allow_nan=False)


def test_example_button_has_the_curve():
    [e] = [e["graph"] for e in api.project("x")["examples"] if e["id"] == "detection-snr"]
    [c] = [n for n in e["nodes"] if n["type"] == "curve"]
    assert c["params"]["x"] == "SNR" and any(w["to"] == c["id"] and w["from"] == "n6" for w in e["edges"])
    assert Graph(e).summaries()["n6"]["literal"]
