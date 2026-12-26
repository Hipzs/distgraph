"""Les textes pour débutants parlent bien des lois et des réglages qui existent (static/learn.js)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from distgraph.blocks import catalog
from distgraph.graph import Graph

SCRIPT = Path(__file__).parent.parent / "src" / "distgraph" / "static" / "learn.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node absent")


@pytest.fixture(scope="module")
def data():
    r = subprocess.run(["node", "--input-type=module", "-e", f"import * as L from {json.dumps(SCRIPT.as_uri())}; console.log(JSON.stringify(L))"], capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_every_law_has_its_sheet(data):
    laws = {b["type"]: b for b in catalog() if b["law"]}
    assert set(data["LAWS"]) == set(laws)
    nodes = []
    for t, sheet in data["LAWS"].items():
        assert set(sheet["set"]) == {p["name"] for p in laws[t]["params"] if p["label"] != "dim" or t == "vector"}, t
        assert sheet["life"] and set(sheet["near"]) <= set(laws) - {t}
        nodes += [{"id": f"{t}-{k}-{i}", "type": t, "name": "x", "params": {k: v}} for k, (_, *values) in sheet["set"].items() for i, v in enumerate(values)]
    r = Graph({"nodes": nodes, "edges": []}).summaries()
    assert len(r) == len(nodes) and not {i: v["error"] for i, v in r.items() if "error" in v}


def test_the_guide_reaches_every_scalar_law(data):
    ask, seen, laws, todo = data["ASK"], set(), set(), ["start"]
    while todo:
        k = todo.pop()
        assert k not in seen
        seen.add(k)
        for _, _, to in ask[k]["a"]:
            todo.append(to) if isinstance(to, str) else laws.update(to)
    assert seen == set(ask) and laws == set(data["LAWS"]) - {"constant", "vector"}


def test_words(data):
    words = [w for t in data["TERMS"].values() for w in t["match"]]
    assert len(words) == len(set(words)) and not any("NaN" in t["pic"] or not t["say"] for t in data["TERMS"].values())


def test_the_lexicon_is_sorted_by_chapter(data):
    ids = [t for group in data["CHAPTERS"].values() for t in group]
    assert sorted(ids) == sorted(data["TERMS"])     # chaque mot, une seule fois
