"""Réunir des blocs dans l'interface ne change aucun résultat (static/composite.js)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from distgraph.api import DETECTION, EXAMPLE
from distgraph.blocks import catalog
from distgraph.graph import Graph

SCRIPT = Path(__file__).parent.parent / "src" / "distgraph" / "static" / "composite.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node absent")


def node(code, **data):
    code = f"import * as C from {json.dumps(SCRIPT.as_uri())};" \
           "const D = JSON.parse(await new Promise(ok => { let s = ''; process.stdin.on('data', c => s += c).on('end', () => ok(s)); }));" \
           f"const B = Object.fromEntries(D.blocks.map(b => [b.type, b])), out = x => console.log(JSON.stringify(x)); {code}"
    r = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps({"blocks": catalog(), **data}),
                       capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


GROUP = """const g0 = { variables: [], ...D.graph }, r = C.group(g0, D.ids, B, {}, "Mon bloc");
    const root = { ...r.graph, custom: { [r.id]: r.definition } };"""


def group(graph, ids, more="out({ root, id: r.id, node: r.node });"):
    return node(GROUP + more, graph=graph, ids=ids)


def means(graph):
    return {graph["nodes"][k]["name"]: v for k, v in enumerate(Graph(graph).summaries()[n["id"]].get("mean") for n in graph["nodes"])}


@pytest.mark.parametrize("graph, ids", [
    (EXAMPLE, ["n1", "n2"]), (EXAMPLE, ["n2", "n4"]), (EXAMPLE, ["n1", "n2", "n3", "n4"]), (EXAMPLE, ["n3"]),
    (DETECTION, ["n3", "n4", "n5"]), (DETECTION, ["n1", "n2", "n3", "n4", "n5", "n6"]), (DETECTION, ["n3", "n4", "n5", "n6"]), (DETECTION, ["n2", "n4"]),
])
def test_grouping_changes_no_result(graph, ids):
    before, after = means(graph), means(group(graph, ids)["root"])
    left = [k for k in after if k in before]
    assert len(left) == len(graph["nodes"]) - len(ids)
    for k in left:
        assert after[k] == pytest.approx(before[k], abs=2e-3)
    last = graph["nodes"][-1]
    if last["id"] in ids:
        assert after["Mon bloc"] == pytest.approx(before[last["name"]], abs=2e-3)


def test_project_variables_become_settings():
    out = group(DETECTION, ["n1", "n3", "n4"])
    d = out["root"]["custom"][out["id"]]
    assert d["variables"] == [{"name": "A", "value": 2}] and out["root"]["nodes"][-1]["params"] == {"A": "A"}
    assert [n["name"] for n in d["nodes"] if n["id"] in d["inputs"]] == ["Bruit"]


def test_ports_follow_their_blocks():
    """Changer l'ordre des entrées, ou en retirer une, garde les bons fils."""
    move = """const d = root.custom[r.id], [a, b] = d.inputs, name = i => d.nodes.find(n => n.id === i).name;
        const wires = () => root.edges.filter(e => e.to === r.node).map(e => [root.nodes.find(n => n.id === e.from).name, name(d.inputs[e.port])]);
        const one = wires(); d.nodes.find(n => n.id === a).y += 5000; C.refreshPorts(root, r.id); const two = wires();
        d.nodes = d.nodes.filter(n => n.id !== a); C.refreshPorts(root, r.id); out([one, two, wires(), d.inputs.length]);"""
    one, two, three, count = group(DETECTION, ["n3", "n4", "n5", "n6"], move)
    assert all(a == b for a, b in one + two + three) and len(one) == len(two) == 2 and len(three) == count == 1


def test_library_never_overwrites_a_different_block():
    code = GROUP + """const p = C.bundle(r.id, root.custom, {}), other = structuredClone(root.custom);
        const same = C.bring(p, other, {}); other[r.id].label = "Modifié"; const fresh = C.bring(p, other, {});
        out({ same: same === r.id, fresh: fresh !== r.id, labels: Object.values(other).map(d => d.label), nodes: other[fresh].nodes.length === other[r.id].nodes.length });"""
    assert node(code, graph=EXAMPLE, ids=["n1", "n2"]) == {"same": True, "fresh": True, "labels": ["Modifié", "Mon bloc"], "nodes": True}


def test_link_round_trip_and_refusals():
    code = GROUP + """const text = await C.pack(root), back = C.clean(await C.unpack(text), B);
        const bad = async g => { try { C.clean(g, B); return "accepté"; } catch (e) { return e.message; } };
        out({ back, size: text.length, url: /^[\\w-]+$/.test(text), bad: [await bad({}), await bad({ nodes: [{ id: "n1", type: "constructor" }] }), await bad({ nodes: [{ id: "n1", type: "bloc:x" }] }),
          await bad({ nodes: [], custom: { "__x": { nodes: [] } } }), await bad({ nodes: [{ id: "a\\"]", type: "die" }] })] });"""
    out = node(code, graph=DETECTION, ids=["n3", "n4"])
    Graph(out["back"]).summaries()
    assert out["size"] < 2000 and out["url"] and "accepté" not in out["bad"]


def test_assistant_keeps_composite_blocks():
    code = f"""const A = await import({json.dumps((SCRIPT.parent / 'assistant.js').as_uri())});""" + GROUP + """
        const blocks = { ...B, [r.id]: C.describe(r.id, r.definition) };
        A.projectText(root, blocks, {}, null); A.instructions(blocks);
        const done = A.apply([{ action: "ajouter", bloc: { type: "dé", params: {} } }], root, blocks);
        out({ kept: JSON.stringify(done.graph?.custom) === JSON.stringify(root.custom), more: done.graph?.nodes.length - root.nodes.length, text: done.text });"""
    out = node(code, graph=EXAMPLE, ids=["n1", "n2"])
    assert out["kept"] and out["more"] == 1, out


def test_only_blocks_that_depend_on_a_change_are_recomputed():
    """Les pointillés entourent le bloc modifié et ceux qui le suivent, pas les autres."""
    code = GROUP + """const seen = (g, change) => { const a = C.causes(g, g.custom), h = structuredClone(g); change(h); const b = C.causes(h, h.custom); return h.nodes.filter(n => a[n.id] !== b[n.id]).map(n => n.name).sort(); };
        const by = (g, name) => g.nodes.find(n => n.name === name);
        out({ param: seen(g0, g => { by(g, "Puissance du bruit").params.f = "exp"; }),
          variable: seen(g0, g => { g.variables.find(v => v.name === "A").value = 3; }),
          unused: seen(g0, g => { g.variables.push({ name: "zz", value: 3 }); }),
          moved: seen(g0, g => { for (const n of g.nodes) { n.x += 5; n.name += "!"; } }),
          wire: seen(g0, g => { g.edges = g.edges.filter(e => e.to !== "n6"); }),
          inside: seen(root, g => { g.custom[r.id].nodes[0].params.f = "exp"; }),
          loop: seen(g0, g => { g.edges.push({ from: "n3", to: "n3", port: 0 }); }).length > 0 });"""
    out = node(code, graph=DETECTION, ids=["n4"])
    assert out == {"param": sorted(["Détection", "Puissance du bruit"]), "variable": sorted(["Signal", "Signal + bruit", "Puissance avec signal", "Détection"]),
                   "unused": [], "moved": [], "wire": ["Détection"], "inside": sorted(["Mon bloc", "Détection"]), "loop": True}
