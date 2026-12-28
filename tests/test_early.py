"""Les blocs qui s'affichent un par un, et les n tirages dont la loi est connue."""
import json
import subprocess
import sys

import numpy as np
import pytest

from distgraph import normal, sample
from distgraph.api import handle_json
from distgraph.examples import EXAMPLES
from distgraph.usages import PROJECTS

BY = {e["id"]: e["graph"] for e in [*EXAMPLES, *PROJECTS] if e.get("graph")}


def run(graph, **more):
    seen = []
    out = json.loads(handle_json("/api/evaluate", json.dumps({"graph": graph, **more}), lambda t: seen.append(json.loads(t))))
    return out["ok"]["results"], seen


def test_blocks_arrive_one_by_one():
    full, seen = run(BY["enchere"])
    assert [len(s) for s in seen] == [1] * 5 and [k for s in seen for k in s][:3] == ["a", "b", "c"]
    for s in seen:
        for k, r in s.items():
            assert r["early"] and r["mean"] == pytest.approx(full[k]["mean"]) and "early" not in full[k]


@pytest.mark.parametrize("name", ["test-medical", "prix-logement", "meteo", "puce-memoire", "position-gps"])
def test_previews_never_replace_a_richer_result(name):
    full, seen = run(BY[name])
    for s in seen:
        for k, r in s.items():
            assert "report" not in full[k] and "error" not in full[k]


def test_numbers_come_without_sympy():
    code = "import sys, json; sys.modules['sympy'] = None\nfrom distgraph.api import handle_json\nprint(handle_json('/api/evaluate', sys.stdin.read()))"
    out = subprocess.run([sys.executable, "-c", code], input=json.dumps({"graph": BY["puce-memoire"], "plain": True}), capture_output=True, text=True, timeout=60)
    assert json.loads(out.stdout)["ok"]["results"]["c"]["mean"] == pytest.approx(.2881, abs=1e-3), out.stderr


def test_the_worst_of_100000_is_drawn_directly():
    x = normal(0, 1).repeat(100_000, "max")
    drawn, = sample(20_000, x, seed=1)
    assert drawn.mean() == pytest.approx(x.mean(), abs=.01) and drawn.std() == pytest.approx(x.std(), rel=.03)
    y = normal(0, 1)
    a, b = sample(20_000, y, y + y.repeat(5000, "sum"), seed=1)
    assert np.corrcoef(a, b - a)[0, 1] == pytest.approx(0, abs=.03)          # des tirages neufs, indépendants de y


def test_the_chip_can_be_analysed():
    out = json.loads(handle_json("/api/influence", json.dumps({"graph": BY["puce-memoire"], "node": "c"})))
    assert "ok" in out, out
