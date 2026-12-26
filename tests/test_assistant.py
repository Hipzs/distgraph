"""Assistant : ce que le modèle peut demander est vérifié avant de toucher au projet (static/assistant.js)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from distgraph.blocks import catalog
from distgraph.graph import Graph
from distgraph.server import STATIC

SCRIPT = Path(__file__).parent.parent / "src" / "distgraph" / "static" / "assistant.js"
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="node absent")


def node(code, **data):
    code = f"import * as A from {json.dumps(SCRIPT.as_uri())};" \
           "const D = JSON.parse(await new Promise(ok => { let s = ''; process.stdin.on('data', c => s += c).on('end', () => ok(s)); }));" \
           f"const B = Object.fromEntries(D.blocks.map(b => [b.type, b])); {code}"
    out = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps({"blocks": catalog(), **data}),
                         capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def block(i, kind, name, **params):
    defaults = {p["name"]: p["default"] for b in catalog() if b["type"] == kind for p in b["params"]}
    return {"id": i, "type": kind, "name": name, "x": 40, "y": 40, "params": defaults | params}


PROJECT = {"nodes": [block("n1", "die", "Dé"), block("n2", "normal", "Bruit"), block("n3", "sub", "Écart")],
           "edges": [{"from": "n1", "to": "n3", "port": 0}], "variables": [{"name": "SNR", "value": 10}]}


def run(actions, graph=PROJECT):
    out = node("""const before = JSON.stringify(D.graph); let r;
        try { r = A.apply(D.actions, D.graph, B); } catch (e) { r = { error: e.message }; }
        console.log(JSON.stringify({ ...r, intact: before === JSON.stringify(D.graph) }));""", actions=actions, graph=graph)
    assert out["intact"]        # l'original n'est jamais modifié : « Annuler » reste possible
    if "graph" in out:
        Graph(out["graph"])     # toujours un projet valide
    return out


@needs_node
def test_nested_blocks_are_created_wired_and_computed():
    out = run([{"action": "ajouter", "bloc": {"type": "compare", "params": {"op": ">", "value": 8}, "entrees": [
        {"type": "repeat", "nom": "Deux dés", "params": {"n": 2, "agg": "sum"}, "entrees": [{"type": "die"}]}]}}],
        {"nodes": [], "edges": [], "variables": []})
    g = Graph(out["graph"])
    assert g[g.nodes[out["last"]]["name"]].law().mean == pytest.approx(10 / 36)
    assert "Deux dés" in g.names()
    assert out["text"] == "J'ajoute « Dé », « Deux dés » (tirages 2, somme) et « Événement : comparer A et B » (>, valeur de b 8)."
    spots = [(n["x"], n["y"]) for n in out["graph"]["nodes"]]
    assert len(set(spots)) == 3 and spots[0][0] < spots[1][0] < spots[2][0]


@needs_node
def test_existing_blocks_by_id_or_name():
    out = run([{"action": "ajouter", "bloc": {"type": "max", "entrees": ["n1", "Bruit"]}}])
    assert [e for e in out["graph"]["edges"] if e["to"] == "n4"] == [{"from": "n1", "to": "n4", "port": 0}, {"from": "n2", "to": "n4", "port": 0}]


@needs_node
def test_every_french_word_is_understood():
    """Les mots donnés au modèle (blocs, réglages, choix) sont sans ambiguïté et reviennent au bon identifiant."""
    out = node("""const lines = Object.fromEntries(A.grammar(B, []).split("\\n").map(l => [l.split(" ::= ")[0], l]));
        const bad = [];
        D.blocks.filter(b => !b.old).forEach((b, i) => {
          const word = lines["b" + i].match(/type\\\\":" \\("\\\\"(.+?)\\\\"/)[1], alts = (lines["b" + i + "p"] ?? "").matchAll(/"\\\\"([^"]+?)\\\\":" (\\([^)]*(?:\\)[^)|]*)*\\)|val|str)/g);
          const params = [...alts]; if (params.length !== b.params.filter(p => !["matrix", "drawing", "lines"].includes(p.kind)).length) bad.push([b.type, params.length]);
          b.params.filter(p => !["matrix", "drawing", "lines"].includes(p.kind)).forEach((p, j) => {
            const values = p.kind === "choice" ? [...params[j][2].matchAll(/"\\\\"(.+?)\\\\""/g)].map(m => m[1]) : [p.default];
            values.forEach((v, k) => {
              const n = A.apply([{ action: "ajouter", bloc: { type: word, params: { [params[j][1]]: v } } }], { nodes: [], edges: [], variables: [] }, B).graph.nodes[0];
              if (n.type !== b.type || n.params[p.name] !== (p.kind === "choice" ? p.choices[k][0] : p.default)) bad.push([word, params[j][1], v]);
            });
          });
        });
        console.log(JSON.stringify(bad));""")
    assert out == []


@needs_node
def test_other_actions():
    g = run([{"action": "relier", "de": "n2", "vers": "n3"}, {"action": "regler", "bloc": "n2", "params": {"sigma": "2*SNR", "mu": "1,5"}},
             {"action": "renommer", "bloc": "n2", "nom": "Dé"}, {"action": "variable", "nom": "SNR", "valeur": 12}])["graph"]
    assert {"from": "n2", "to": "n3", "port": 1} in g["edges"]          # la première entrée libre
    assert g["nodes"][1]["params"]["mu"] == 1.5 and g["nodes"][1]["params"]["sigma"] == "2*SNR"
    assert g["nodes"][1]["name"] == "Dé 2" and g["variables"] == [{"name": "SNR", "value": 12}]
    g = run([{"action": "supprimer", "bloc": "n1"}])["graph"]
    assert len(g["nodes"]) == 2 and not g["edges"]


@needs_node
@pytest.mark.parametrize("action", [
    {"action": "ajouter", "bloc": {"type": "constructor"}},
    {"action": "ajouter", "bloc": {"type": "die", "params": {"sides": -1}}},
    {"action": "ajouter", "bloc": {"type": "die", "params": {"sides": 2.5}}},
    {"action": "ajouter", "bloc": {"type": "normal", "params": {"couleur": 1}}},
    {"action": "ajouter", "bloc": {"type": "normal", "params": {"mu": "a;b"}}},
    {"action": "ajouter", "bloc": {"type": "apply", "params": {"f": "sinus"}, "entrees": ["n1"]}},
    {"action": "ajouter", "bloc": {"type": "sub", "entrees": ["n1", "n2", "n2"]}},
    {"action": "ajouter", "bloc": {"type": "add", "entrees": ["n9"]}},
    {"action": "relier", "de": "n3", "vers": "n3"},
    {"action": "relier", "de": "n1", "vers": "n2"},
    {"action": "variable", "nom": "2x", "valeur": 1},
    {"action": "effacer tout"},
    None,
])
def test_impossible_actions_change_nothing(action):
    out = run([{"action": "supprimer", "bloc": "n2"}, action])
    assert out["error"] and "graph" not in out


@needs_node
def test_model_is_told_and_limited_to_the_catalog():
    out = node("console.log(JSON.stringify({ i: A.instructions(B), g: A.grammar(B, D.graph.nodes), e: A.grammar(B, []), p: A.projectText(D.graph, B, { n1: { mean: 3.5, std: 1.70783 }, n2: { error: 'cassé' } }, 'n2') }));", graph=PROJECT)
    types = re.findall(r'^b\d+ ::= "\{\\"type\\":" \("\\"(.+?)\\""', out["g"], re.M)
    assert len(set(types)) == sum(not b["old"] for b in catalog())
    names = re.findall(r"^(\w+) ::=", out["g"], re.M)
    assert len(set(names)) == len(names) and "root" in names
    assert '\nid ::= "\\"Dé\\"" | "\\"Bruit\\"" | "\\"Écart\\""\n' in out["g"]
    assert "supprimer" not in out["e"] and "id" not in re.findall(r"\w+", re.sub(r'"(\\.|[^"\\])*"', "", out["e"]))
    assert all(re.search(rf"^{re.escape(t)}( |$)", out["i"], re.M) for t in types)
    assert '"Dé" : dé' in out["p"] and "moyenne 3.5, écart-type 1.708" in out["p"] and "erreur : cassé" in out["p"] and "= Dé" in out["p"]


def test_local_server_knows_every_script():
    served = {name for name, _ in STATIC.values()}
    for f in served & {p.name for p in SCRIPT.parent.glob("*.js")}:
        for name in re.findall(r"""^import .*from "\./([\w.]+)";""", (SCRIPT.parent / f).read_text("utf-8"), re.M):
            assert name in served
    assert "llm.worker.js" in served
