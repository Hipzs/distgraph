"""Chaque construction en blocs de base redonne la loi du bloc d'origine (recipes.py)."""
import numpy as np
import pytest

from distgraph.blocks import BLOCKS, catalog
from distgraph.graph import Graph
from distgraph.recipes import RECIPES, WORDS, build

CASES = [(t, {}) for t in RECIPES] + [
    *[("repeat", {"agg": a, "n": 5, "k": 2}) for a in ("mean", "max", "min", "kth_largest", "kth_smallest", "sum_top", "sum_bottom")], ("repeat", {"n": 1000, "k": 50, "agg": "sum_top"}),
    *[("logic", {"op": o, "k": 1}) for o in ("or", "not", "atleast")], ("mixture", {"p": "q"}), ("db", {"kind": "amplitude"}), ("convert", {"mode": "clip", "full": 1}), ("convert", {"full": "q", "bits": 2}),
    ("shortfall", {"side": "below"}), ("path", {"kind": "memory", "start": 5}), ("path", {"start": 3, "n": 2}), *[("system", {"kind": k, "k": 1}) for k in ("parallel", "k")],
    *[("echo", {"target": t, "snr": 6, "pulses": 3}) for t in ("none", "0", "2", "3", "4")], ("cfar", {"way": "os", "target": "3", "pfa": 0.01}), ("project", {"what": "cost"}), ("return_level", {"years": "20*q"})]


@pytest.mark.parametrize("type,params", CASES)
def test_the_construction_gives_the_same_law(type, params):
    if type == "db" and not params:
        source = {"id": "s", "type": "exponential", "name": "X", "params": {}}
        data = {"nodes": [source, {"id": "n1", "type": type, "name": "b", "params": params}], "edges": [{"from": "s", "to": "n1", "port": 0}]}
    else:
        data = {"nodes": [{"id": "n1", "type": type, "name": "b", "params": params}], "edges": []}
    r = build({**data, "variables": [{"name": "q", "value": 0.7}]}, "n1")
    assert {n["type"] for n in r["graph"]["nodes"]} <= set(BLOCKS) | {"scope"}
    out = Graph(r["graph"]).summaries()
    assert not {i: v["error"] for i, v in out.items() if "error" in v}
    a, b = out[r["original"]], out[r["end"]]
    scale = max(b["std"], abs(np.real(b["mean"])) * .01, 1e-6)
    assert a["mean"] == pytest.approx(b["mean"], abs=.02 * scale)
    if r["compare"] == "law":
        assert a["std"] == pytest.approx(b["std"], rel=.03, abs=1e-6)
    assert len({n["name"] for n in r["graph"]["nodes"]}) == len(r["graph"]["nodes"]) and r["say"].endswith((".", "»."))


def test_recipes_only_use_simpler_blocks():
    basic = {t for t in BLOCKS if t not in RECIPES and t not in WORDS}
    for t in RECIPES:
        r = build({"nodes": [{"id": "n1", "type": t, "name": "b", "params": {}}], "edges": []}, "n1")
        own = {n["type"] for n in r["graph"]["nodes"]} - {t, "scope"}
        assert own <= basic | {"repeat"}, t


def test_the_catalogue_marks_them():
    made = {b["type"]: b["made"] for b in catalog()}
    assert made["repeat"] == "blocks" and made["add"] is None and made["queue"].endswith(".")
    assert not set(RECIPES) & set(WORDS) and set(RECIPES) | set(WORDS) <= set(BLOCKS)
