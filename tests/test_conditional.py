"""« Loi conditionnelle à un seuil » : la condition se règle dans le bloc, et sort aussi vers d'autres blocs."""
import numpy as np
import pytest
from scipy import stats

from distgraph.export import figures
from distgraph.graph import Graph


def project(params, extra=(), wires=(), variables=()):
    nodes = [{"id": "a", "type": "die", "name": "Dé 1", "params": {}}, {"id": "b", "type": "die", "name": "Dé 2", "params": {}}, {"id": "s", "type": "add", "name": "Total", "params": {}},
             {"id": "t", "type": "conditional", "name": "Sachant", "params": params}, *({"id": i, "type": t, "name": i, "params": p} for i, t, p in extra)]
    edges = [("a", "s", 0), ("b", "s", 0), ("s", "t", 0), *wires]
    return {"nodes": nodes, "variables": list(variables), "edges": [{"from": e[0], "to": e[1], "port": e[2], **({"out": e[3]} if len(e) > 3 else {})} for e in edges]}


@pytest.mark.parametrize("op,value,high,keep", [(">", 8, 0, lambda s: s > 8), (">=", 8, 0, lambda s: s >= 8), ("<", 5, 0, lambda s: s < 5), ("<=", 5, 0, lambda s: s <= 5),
                                                ("==", 7, 0, lambda s: s == 7), ("in", 4, 6, lambda s: 4 <= s <= 6), ("out", 4, 6, lambda s: not 4 <= s <= 6)])
def test_threshold_on_x(op, value, high, keep):
    r = Graph(project({"op": op, "value": value, "high": high})).summaries()
    kept = [i + j for i in range(1, 7) for j in range(1, 7) if keep(i + j)]
    assert r["t"]["exact"] and r["t"]["mean"] == pytest.approx(np.mean(kept))
    assert r["t"]["given"] == pytest.approx(len(kept) / 36) == pytest.approx(r["t:1"]["mean"])
    assert "unrelated" not in r["t"]


def test_condition_on_another_variable():
    r = Graph(project({"op": ">=", "value": 5}, wires=[("a", "t", 1)])).summaries()
    assert r["t"]["mean"] == pytest.approx(9)


def test_an_independent_condition_is_reported():
    r = Graph(project({"op": ">", "value": 8}, [("c", "fresh", {})], [("s", "c", 0), ("c", "t", 1)])).summaries()
    assert r["t"]["mean"] == pytest.approx(7) and r["t"]["unrelated"]


def test_condition_feeds_value_by_event_with_the_same_draw():
    extra = [("z", "constant", {"value": 0}), ("w", "where", {})]
    r = Graph(project({"op": ">", "value": 8}, extra, [("t", "w", 0, 1), ("s", "w", 1), ("z", "w", 2)])).summaries()
    assert r["w"]["mean"] == pytest.approx(100 / 36)


def test_continuous_and_random_threshold():
    n = {"id": "x", "type": "normal", "name": "X", "params": {}}
    g = {"nodes": [n, {"id": "t", "type": "conditional", "name": "T", "params": {"value": "k"}}], "variables": [{"name": "k", "value": 1}], "edges": [{"from": "x", "to": "t", "port": 0}]}
    assert Graph(g).summaries()["t"]["mean"] == pytest.approx(stats.truncnorm(1, np.inf).mean(), rel=1e-4)
    g["nodes"].append({**n, "id": "y", "name": "Y"})
    g["edges"].append({"from": "y", "to": "t", "port": 2})
    r = Graph(g).summaries()["t"]
    assert r["mean"] == pytest.approx(1 / np.sqrt(np.pi), abs=.02) and "unrelated" not in r


def test_errors_and_exports():
    g = project({"value": 8})
    assert [row[0] for row in figures(Graph(g))][-2:] in (["Sachant (condition)", "Sachant"], ["Sachant", "Sachant (condition)"])
    g["edges"] = [e for e in g["edges"] if e["to"] != "t"]
    assert "« X »" in Graph(g).summaries()["t"]["error"]
    assert "jamais" in Graph(project({"value": 50})).summaries()["t"]["error"]


def test_inside_a_composite_block():
    inner = {"label": "Bon total", "help": "", "variables": [{"name": "k", "value": 8}], "inputs": ["i"], "outputs": ["o", "c"],
             "nodes": [{"id": "i", "type": "input", "name": "X", "params": {}}, {"id": "t", "type": "conditional", "name": "T", "params": {"value": "k"}},
                       {"id": "o", "type": "output", "name": "Y", "params": {}}, {"id": "c", "type": "output", "name": "C", "params": {}}],
             "edges": [{"from": "i", "to": "t", "port": 0}, {"from": "t", "to": "o", "port": 0}, {"from": "t", "to": "c", "port": 0, "out": 1}]}
    g = project({}, [("m", "bloc:x", {})], [("s", "m", 0)])
    g["custom"] = {"bloc:x": inner}
    r = Graph(g).summaries()
    assert r["m"]["mean"] == pytest.approx(10) and r["m:1"]["mean"] == pytest.approx(10 / 36)


def test_search_can_turn_its_threshold():
    from distgraph.solve import solve
    g = {"nodes": [{"id": "x", "type": "normal", "name": "X", "params": {}}, {"id": "t", "type": "conditional", "name": "T", "params": {"value": 0}}], "edges": [{"from": "x", "to": "t", "port": 0}]}
    assert solve(Graph(g), "t", "t/value", stats.truncnorm(1, np.inf).mean())["value"] == pytest.approx(1, abs=.02)
