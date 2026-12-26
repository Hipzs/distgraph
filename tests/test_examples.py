import json

import pytest

from distgraph import api
from distgraph.examples import EXAMPLES
from distgraph.graph import Graph


def run(e):
    r = Graph(e["graph"]).summaries()
    json.dumps(r, allow_nan=False)
    return r


@pytest.mark.parametrize("e", api.project("x")["examples"], ids=lambda e: e["id"])
def test_every_example_works(e):
    r = run(e)
    assert not [i for i, v in r.items() if "error" in v], r
    ids = {n["id"] for n in e["graph"]["nodes"]}
    assert e["select"] in ids and len(ids) == len(e["graph"]["nodes"]) and e["title"] and e["text"] and e["look"]
    assert all(w["from"] in ids and w["to"] in ids for w in e["graph"]["edges"])
    Graph(e["graph"]).to_python()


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
