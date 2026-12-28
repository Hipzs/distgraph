import base64
import copy
import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from distgraph import Graph
from distgraph.blocks import BLOCKS
from distgraph.api import EXAMPLE, handle_json
from distgraph.server import make_server


def test_example_and_python_export():
    g = Graph(EXAMPLE)
    assert g["4 dés, garder 3"].mean() == pytest.approx(12.2446, abs=1e-4)
    assert g["Victoire"].exact
    scope = {}
    exec(g.to_python(), scope)
    assert scope["victoire"].mean() == pytest.approx(g["Victoire"].mean())


def test_every_block_works_with_defaults():
    for b in BLOCKS.values():
        ports = [p for p in range(3 if b.type == "formula" else len(b.inputs)) for _ in range(3 if b.variadic else 1)]
        source = {"type": "vector", "params": {"kind": "real"}} if b.inputs and b.inputs[0][1] == "vecteur" else {"type": "die"}
        # Une entrée « 0 ou 1 » attend un événement, pas un dé.
        feed = [{"type": "dataset"} if b.inputs[p if p < len(b.inputs) else 0][1] == "données" else {"type": "bernoulli"} if b.inputs[p if p < len(b.inputs) else 0][1] == "0 ou 1" else source for p in ports]
        g = Graph({"nodes": [{"id": f"d{i}", "name": "d", **f} for i, f in enumerate(feed)]
                   + [{"id": "x", "type": b.type, "name": "résultat", "params": {"servers": 2} if b.type == "queue" else {}}],
                   "edges": [{"from": f"d{i}", "to": "x", "port": p} for i, p in enumerate(ports)]})
        law = g.evaluate()["x"]
        assert not isinstance(law, Exception), (b.type, law)
        summary = g.summaries()["x"]
        json.dumps(summary, allow_nan=False)
        assert bool(summary["formula"]) == law.exact, b.type
        assert bool(summary["expectation"]) == (law.exact and "versus" not in summary), b.type      # une comparaison de lois est un nombre
        assert b.help, b.type
        scope = {}
        exec(g.to_python(), scope)
        assert scope["resultat"].mean() == pytest.approx(law.mean, rel=1e-6 if law.exact else 1e-3), b.type      # simulé : le script a ses propres tirages


def test_imported_matrix(server):
    n = 40
    m = 0.5 ** abs(np.subtract.outer(np.arange(n), np.arange(n))) * np.exp(1j * np.subtract.outer(np.arange(n), np.arange(n)))
    buf = io.BytesIO()
    np.save(buf, m)
    r = call(server, "/api/matrix", {"name": "h.npy", "data": base64.b64encode(buf.getvalue()).decode()})
    assert r["size"] == n and r["complex"]
    graph = {"nodes": [{"id": "v", "type": "vector", "name": "h", "params": {"cov": {"ref": r["key"]}}},
                       {"id": "s", "type": "reduce", "name": "s", "params": {"agg": "sum"}}],
             "edges": [{"from": "v", "to": "s"}], "matrices": {r["key"]: r["matrix"]}}
    call(server, "/api/save", {"graph": graph})
    out = call(server, "/api/evaluate", {"graph": graph, "draft": True})
    assert out["results"]["s"]["std"] == pytest.approx(m.sum().real ** 0.5)
    scope = {}
    exec(out["python"], scope)                       # relit la matrice dans le projet
    assert scope["s"].std() == pytest.approx(m.sum().real ** 0.5)
    assert call_text(server, "/api/sample", {"graph": graph, "nodes": ["v"], "n": 5}).count("(re)") == n


def test_correlated_vector_keeps_component_formula():
    g = Graph({"nodes": [{"id": "v", "type": "vector", "name": "v", "params": {"corr": "matrix"}},
                         {"id": "p", "type": "apply", "name": "p", "params": {"f": "abs2"}}],
               "edges": [{"from": "v", "to": "p"}]})
    p = g.summaries(n_samples=5000)["p"]
    assert not p["exact"] and not p["formula"] and "Exp" in p["marginal"][0]


def test_vector_product_keeps_component_formula():
    g = Graph({"nodes": [{"id": "s", "type": "modulus", "name": "s", "params": {"dim": 3}},
                         {"id": "h", "type": "vector", "name": "h", "params": {"cov": {"rows": [[2, 1, 0], [1, 2, 0], [0, 0, 2]]}}},
                         {"id": "y", "type": "mul", "name": "y"}, {"id": "p", "type": "apply", "name": "p", "params": {"f": "abs2"}}],
               "edges": [{"from": "s", "to": "y"}, {"from": "h", "to": "y"}, {"from": "y", "to": "p"}]})
    out = g.summaries(n_samples=5000)
    assert "CN" in out["y"]["marginal"][0] and "moyenne } 2" in out["p"]["marginal"][0]
    assert out["p"]["expectation"].endswith("= 2")


def test_zero_median_is_displayed_as_zero():
    from distgraph import normal
    assert dict(normal(0, 1).law().summary()["quantiles"])[0.5] == 0


def test_every_source_is_offered_as_a_law():
    from distgraph.blocks import BLOCKS, LAWS
    offered = [t for types in LAWS.values() for t in types]
    assert sorted(offered) == sorted(t for t, b in BLOCKS.items() if (b.group == "Lois de probabilité" or t == "vector") and t != "input")     # « input » : port d'un bloc composé


def test_web_entry_point():
    ok = json.loads(handle_json("/api/evaluate", json.dumps({"graph": EXAMPLE})))["ok"]
    assert ok["results"]["n1"]["mean"] == 3.5 and "die" in ok["python"]
    csv = json.loads(handle_json("/api/sample", json.dumps({"graph": EXAMPLE, "nodes": ["n1"], "n": 3})))["ok"]
    assert csv.count("\n") == 4
    assert "vide" in json.loads(handle_json("/api/matrix", '{"name": "a.csv", "data": ""}'))["error"]


def test_errors_stay_local():
    g = Graph({"nodes": [{"id": "a", "type": "die", "name": "a", "params": {"sides": "x"}},
                         {"id": "b", "type": "max", "name": "b"}, {"id": "c", "type": "die", "name": "c"},
                         {"id": "l", "type": "fresh", "name": "l"}],
               "edges": [{"from": "a", "to": "b"}, {"from": "l", "to": "l"}]})
    r = g.evaluate()
    assert "Variable inconnue" in str(r["a"]) and "entrée" in str(r["b"]) and "boucle" in str(r["l"])
    assert r["c"].mean == 3.5
    g.to_python()


def test_params_cannot_inject_code():
    for t, p in [("table", {"table": "__import__('os'):1"}), ("die", {"sides": "1)+(1"}),
                 ("compare", {"op": "or"})]:
        with pytest.raises(ValueError):
            Graph({"nodes": [{"id": "a", "type": t, "name": "a", "params": p}]}).variable("a")


@pytest.fixture
def server(tmp_path):
    s = make_server(tmp_path / "p.json", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def call(*args, **headers):
    return json.loads(call_text(*args, **headers))


def call_text(server, path, body=None, **headers):
    req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}",
                                 json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json", **headers})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(req).read().decode()


def test_server_roundtrip(server):
    g = copy.deepcopy(call(server, "/api/project")["graph"])
    g["nodes"][0]["params"]["sides"] = 8
    call(server, "/api/save", {"graph": g})
    assert call(server, "/api/project")["graph"] == g
    r = call(server, "/api/evaluate", {"graph": g, "query": {"node": "n1", "x": 7}})
    assert r["results"]["n1"]["query"]["ge"] == pytest.approx(2 / 8)


def test_server_rejects_other_origins(server):
    with pytest.raises(urllib.error.HTTPError, match="403"):
        call(server, "/api/project", Host="evil.example")
    with pytest.raises(urllib.error.HTTPError, match="415"):
        call(server, "/api/save", {"graph": EXAMPLE}, **{"Content-Type": "text/plain"})
