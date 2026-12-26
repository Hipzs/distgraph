import json

import pytest

from distgraph import api
from distgraph.examples import EXAMPLES
from distgraph.graph import Graph
from distgraph.usages import PROJECTS, TRADES


def run(e):
    r = Graph(e["graph"]).summaries()
    json.dumps(r, allow_nan=False)
    return r


@pytest.mark.parametrize("e", api.project("x")["examples"] + PROJECTS, ids=lambda e: e["id"])
def test_every_example_works(e):
    r = run(e)
    assert not [i for i, v in r.items() if "error" in v], r
    ids = {n["id"] for n in e["graph"]["nodes"]}
    assert e["select"] in ids and len(ids) == len(e["graph"]["nodes"]) and e["title"] and e["text"] and e["look"]
    assert all(w["from"] in ids and w["to"] in ids for w in e["graph"]["edges"])
    Graph(e["graph"]).to_python()


def test_trades():
    known = [e["id"] for e in EXAMPLES + PROJECTS]
    assert len(known) == len(set(known)) and {p for t in TRADES for p in t["projects"]} >= {e["id"] for e in PROJECTS}
    assert all(t["projects"] and t["do"] and t["ask"] and set(t["projects"]) <= set(known) for t in TRADES)


def test_what_the_trade_texts_claim():
    r = {e["id"]: run(e) for e in PROJECTS}
    for project, block, value, tol in [("jeu-assemblage", "c", .0127, .0002), ("deux-sur-trois", "c", .970, .002), ("deux-sur-trois", "u", .897, .002), ("cause-commune", "d", 1e-4, 1e-9), ("poutre", "c", 2.6e-4, 5e-5),
                                       ("puce-memoire", "c", .288, .01), ("sondage", "c", .10, .012), ("stock", "c", .0925, .001), ("trajet", "c", .125, .02), ("parc-solaire", "q", 76.2, .3)]:
        assert r[project][block]["mean"] == pytest.approx(value, abs=tol), (project, block)
    assert r["deux-antennes"]["c"]["mean"] < r["deux-antennes"]["u"]["mean"] / 5
    stock = next(e for e in PROJECTS if e["id"] == "stock")
    assert run({**stock, "graph": {**stock["graph"], "variables": [{"name": "stock", "value": 40}]}})["c"]["mean"] == pytest.approx(.458, abs=.005)
    assert r["digue"]["c"]["mean"] > 30 * r["digue"]["u"]["mean"]


def test_what_the_texts_claim():
    by = {e["id"]: run(e) for e in api.project("x")["examples"]}
    assert len(by) == len(EXAMPLES)
    assert by["meilleurs-des"]["t"]["mean"] == pytest.approx(12.24, abs=.01) and by["meilleurs-des"]["u"]["mean"] == pytest.approx(10.5)
    assert by["test-medical"]["g"]["mean"] == pytest.approx(.161, abs=.002)
    assert by["service-le-plus-lent"]["m"]["mean"] == pytest.approx(2.283, abs=.002)
    j = by["liees-sans-correlation"]["j"]["versus"]
    assert abs(j["pearson"]) < .02 and j["explained"][0] > .98
    d1, d2 = (by["fouillis"][i]["detection"] for i in ("d1", "d2"))
    assert d2["threshold"] > d1["threshold"] and d2["pd"] < d1["pd"]
    assert by["discret-continu"]["a"]["nature"] == "continuous"
