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


def test_every_block_has_an_example():
    """Le « ? » d'un bloc ouvre un exemple qui l'utilise : aucun bloc proposé ne doit en manquer."""
    from distgraph.blocks import catalog
    used = {n["type"] for e in api.project("x")["examples"] + PROJECTS for n in e["graph"]["nodes"]}
    wanted = {b["type"] for b in catalog() if not b["old"] and b["group"] != "Entrées et sorties"} | {"scope", "profile", "curve", "map", "sliders"}
    assert wanted <= used, wanted - used


def test_what_the_block_examples_claim():
    by = {e["id"]: e for e in EXAMPLES}
    for project, block, value, tol in [("deux-des-reussis", "l", 1 / 9, 1e-9), ("duree-des-travaux", "e", 9.5, .01), ("loterie", "b", -.6, 1e-9), ("enchere", "m", 175, .01), ("enchere", "k", 150, .01),
                                       ("duree-du-trajet", "t", 1.386, .005), ("puissance-en-db", "d", -2.507, .001), ("cable", "s", .0009, .0001), ("peser-juste", "p", .747, .001)]:
        assert run(by[project])[block]["mean"] == pytest.approx(value, abs=tol), project
    assert run(by["marche-au-hasard"])["e"]["std"] == pytest.approx(30 ** .5)       # un élément d'une trajectoire
    late = run(by["attente-deja-longue"])["g"]
    assert late["exact"] and late["mean"] == pytest.approx(12.282, abs=.001) and late["formula"][0].startswith(r"f(x \mid X > 11) = \frac{1}{0{,}3085")
    either = json.loads(json.dumps(by["deux-des-reussis"]))
    next(n for n in either["graph"]["nodes"] if n["id"] == "l")["params"]["op"] = "or"
    assert run(either)["l"]["mean"] == pytest.approx(5 / 9)


def test_examples_follow_the_chapters_of_the_blocks():
    from distgraph.blocks import CHAPTERS
    order = [CHAPTERS[0], "Représentation des lois", "Analyse de sensibilité", *CHAPTERS[1:]]
    groups = list(dict.fromkeys(e["group"] for e in EXAMPLES))
    assert groups == [c for c in order if c in groups]
    assert len({e["id"] for e in EXAMPLES}) == len(EXAMPLES) == 40


def test_a_file_with_tabs_opens_on_the_visible_one(tmp_path):
    import json
    from distgraph.graph import Graph
    front, other = (next(e["graph"] for e in EXAMPLES if e["id"] == i) for i in ("deux-des", "meteo"))
    path = tmp_path / "p.json"
    path.write_text(json.dumps({**front, "tabs": [{"name": "Météo", "graph": other}, {"name": "Dés"}]}), "utf-8")
    assert "Dé rouge" in Graph.load(path).names()
