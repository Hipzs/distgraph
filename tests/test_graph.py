import copy
import json
import threading
import urllib.error
import urllib.request

import pytest

from distgraph import Graph
from distgraph.blocks import BLOCKS
from distgraph.server import EXAMPLE, make_server


def test_example_and_python_export():
    g = Graph(EXAMPLE)
    assert g["4 dés, garder 3"].mean() == pytest.approx(12.2446, abs=1e-4)
    assert g["Victoire"].exact
    scope = {}
    exec(g.to_python(), scope)
    assert scope["victoire"].mean() == pytest.approx(g["Victoire"].mean())


def test_every_block_works_with_defaults():
    for b in BLOCKS.values():
        ports = [p for p in range(len(b.inputs)) for _ in range(3 if b.variadic else 1)]
        g = Graph({"nodes": [{"id": f"d{i}", "type": "die", "name": "d"} for i in range(len(ports))]
                   + [{"id": "x", "type": b.type, "name": "résultat"}],
                   "edges": [{"from": f"d{i}", "to": "x", "port": p} for i, p in enumerate(ports)]})
        law = g.evaluate()["x"]
        assert not isinstance(law, Exception), (b.type, law)
        json.dumps(law.summary(), allow_nan=False)
        scope = {}
        exec(g.to_python(), scope)
        assert scope["resultat"].mean() == pytest.approx(law.mean), b.type


def test_errors_stay_local():
    g = Graph({"nodes": [{"id": "a", "type": "die", "name": "a", "params": {"sides": "x"}},
                         {"id": "b", "type": "max", "name": "b"}, {"id": "c", "type": "die", "name": "c"},
                         {"id": "l", "type": "fresh", "name": "l"}],
               "edges": [{"from": "a", "to": "b"}, {"from": "l", "to": "l"}]})
    r = g.evaluate()
    assert "nombre attendu" in str(r["a"]) and "entrée" in str(r["b"]) and "boucle" in str(r["l"])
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


def call(server, path, body=None, **headers):
    req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}",
                                 json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json", **headers})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return json.loads(opener.open(req).read())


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
