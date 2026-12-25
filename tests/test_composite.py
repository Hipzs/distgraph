"""Blocs composés : dépliés avant le calcul, ils donnent exactement le résultat de leur contenu."""
import copy

import pytest

from distgraph import api
from distgraph.graph import Graph


def n(i, kind, name=None, **params):
    return {"id": i, "type": kind, "name": name or i, "x": 0, "y": 0, "params": params}


def e(a, b, port=0, out=None):
    return {"from": a, "to": b, "port": port, **({"out": out} if out is not None else {})}


# Entrée « X », réglage « gain » : sorties gain·X et (gain·X)².
AMP = {"label": "Ampli", "help": "", "variables": [{"name": "gain", "value": 2}], "inputs": ["n1"], "outputs": ["n4", "n5"],
       "nodes": [n("n1", "input", "X", trial="normal"), n("n2", "affine", "Gain", a="gain", b=0), n("n3", "apply", "Carré", f="square"),
                 n("n4", "output", "Y"), n("n5", "output", "Puissance")],
       "edges": [e("n1", "n2"), e("n2", "n3"), e("n2", "n4"), e("n3", "n5")]}


def project(**more):
    return {"nodes": [n("n1", "normal", "Bruit", mu=1, sigma=3), n("n2", "bloc:amp", "Ampli A", gain=2), n("n3", "add", "Total")],
            "edges": [e("n1", "n2"), e("n2", "n3", out=1), e("n1", "n3")], "variables": [], "custom": {"bloc:amp": AMP}} | more


def test_same_result_as_its_content():
    data = project()
    before = copy.deepcopy(data)
    r = Graph(data).summaries()
    assert data == before
    assert set(r) == {"n1", "n2", "n2:1", "n3"}
    assert r["n2"]["mean"] == pytest.approx(2) and r["n2"]["std"] == pytest.approx(6) and r["n2"]["exact"]
    assert r["n2:1"]["mean"] == pytest.approx(40)
    assert r["n3"]["mean"] == pytest.approx(41, abs=0.5)          # X et (2X)² restent liés : le même tirage de X
    g = Graph(data)
    assert g.names() == ["Bruit", "Ampli A", "Total"] and g["Ampli A"].mean() == pytest.approx(2)


def test_settings_follow_the_project_variables():
    data = project(variables=[{"name": "g", "value": 5}])
    data["nodes"][1]["params"]["gain"] = "g + 1"
    g = Graph(data)
    assert g["Ampli A"].mean() == pytest.approx(6)
    assert "g" in Graph(data).summaries()["n2"]["literal"]["lines"][0]
    assert g.solve("Ampli A", "g", 10) == pytest.approx(9)
    del data["nodes"][1]["params"]["gain"]                          # réglage absent : valeur par défaut
    assert Graph(data)["Ampli A"].mean() == pytest.approx(2)
    data["custom"] = {"bloc:amp": {**AMP, "nodes": [{**m, "params": {**m["params"], "a": "g"}} if m["id"] == "n2" else m for m in AMP["nodes"]]}}
    assert "Réglage inconnu" in Graph(data).summaries()["n2"]["error"]      # un bloc ne dépend pas du projet qui l'entoure


def test_nested_and_reused():
    twice = {"label": "Double", "variables": [{"name": "k", "value": 3}], "inputs": ["n1"], "outputs": ["n4"],
             "nodes": [n("n1", "input", "X"), n("n2", "bloc:amp", "Un", gain="k"), n("n3", "bloc:amp", "Deux", gain="k+1"), n("n4", "output", "Y")],
             "edges": [e("n1", "n2"), e("n2", "n3"), e("n3", "n4")]}
    data = project(custom={"bloc:amp": AMP, "bloc:two": twice})
    data["nodes"].append(n("n4", "bloc:two", "Chaîne", k=2))
    data["edges"].append(e("n1", "n4"))
    g = Graph(data)
    assert g["Chaîne"].mean() == pytest.approx(6) and g["Ampli A"].mean() == pytest.approx(2)


def test_python_script_gives_the_same_numbers(capsys):
    code = Graph(project()).to_python()
    scope = {}
    exec(code, scope)
    assert scope["ampli_a"].mean() == pytest.approx(2) and scope["ampli_a_puissance"].mean() == pytest.approx(40)
    assert "input" not in code


def test_errors_point_to_the_faulty_block():
    data = project(edges=[])
    assert Graph(data).summaries()["n2"]["error"] == "Branche l'entrée « X »."
    data = project()
    data["custom"] = {"bloc:amp": {**AMP, "edges": AMP["edges"][:2]}}
    assert "sortie « Y »" in Graph(data).summaries()["n2"]["error"]
    data["custom"] = {"bloc:amp": {**AMP, "outputs": []}}
    data["edges"] = [e("n1", "n2")]
    assert "pas de sortie" in Graph(data).summaries()["n2"]["error"]
    data = project()
    data["nodes"][1]["params"]["gain"] = "inconnue"
    assert "Variable inconnue" in Graph(data).summaries()["n2"]["error"]


def test_refused_projects():
    with pytest.raises(ValueError, match="introuvable"):
        Graph(project(custom={}))
    loop = {**AMP, "nodes": [*AMP["nodes"], n("n9", "bloc:amp", "Moi")]}
    with pytest.raises(ValueError, match="se contient"):
        Graph(project(custom={"bloc:amp": loop}))
    bomb = {f"bloc:{k}": {"label": "x", "nodes": [n(f"n{j}", f"bloc:{k + 1}") for j in range(9)], "edges": []} for k in range(12)}
    bomb["bloc:12"] = {"label": "x", "nodes": [], "edges": []}
    with pytest.raises(ValueError, match="Trop de blocs"):
        Graph({"nodes": [n("n1", "bloc:0")], "edges": [], "custom": bomb})


def test_a_wire_straight_from_input_to_output():
    through = {"label": "Rien", "inputs": ["n1"], "outputs": ["n2"], "nodes": [n("n1", "input"), n("n2", "output")], "edges": [e("n1", "n2")]}
    data = project(custom={"bloc:amp": through}, edges=[e("n1", "n2")])
    assert Graph(data)["Ampli A"].mean() == pytest.approx(1)


def test_inside_view_uses_trial_laws():
    r = Graph({**AMP, "custom": {}}).summaries()
    assert r["n4"]["std"] == pytest.approx(2) and r["n5"]["mean"] == pytest.approx(4)


def test_requests_accept_a_composite_block():
    data = project()
    out = api.evaluate({"graph": data, "query": {"node": "n2:1", "x": 0}}, "p.json")["results"]
    assert out["n2:1"]["query"]["ge"] == pytest.approx(1)
    assert api.sample({"graph": data, "nodes": ["n2", "n3"], "n": 3, "seed": 1}).startswith("Ampli A,Total\n")
    assert api.derive({"graph": data, "node": "n2"})["steps"]


HOSTILE = ["__import__('os').system('echo aie')", "1); print('aie'", "x\nprint('aie')", "print('aie')", {"a": 1}, ["print('aie')"], None]


@pytest.mark.parametrize("bad", HOSTILE, ids=str)
def test_a_received_project_cannot_run_code(bad, capsys):
    """Un lien peut venir de n'importe qui : aucun de ses champs n'est exécuté, ni ici ni dans le script exporté."""
    from distgraph.blocks import BLOCKS
    for kind, block in BLOCKS.items():
        for p in [*block.params, None]:
            node = {**n("n1", kind, bad if p is None else "x"), "params": {p.name: bad} if p else {}}
            inner = {**AMP, "label": bad, "nodes": [node], "edges": [], "inputs": [], "outputs": ["n1"], "variables": []}
            for data in ({"nodes": [node]}, {"nodes": [n("n2", "bloc:x", bad)], "custom": {"bloc:x": inner}}):
                try:
                    code = Graph({**data, "edges": []}).to_python()
                except (ValueError, TypeError, KeyError, AttributeError):
                    continue
                import ast
                calls = [c.func.id for c in ast.walk(ast.parse(code)) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
                prints = [c for c in ast.walk(ast.parse(code)) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "print"]
                assert "__import__" not in calls and all(len(c.args) == 3 for c in prints), (kind, p and p.name, code)
    assert "aie" not in capsys.readouterr().out


def test_fit_route():
    import json
    out = json.loads(api.handle_json("/api/fit", json.dumps({"text": "x\n1\n2\n3\n4\n5.5\n"})))
    assert out["ok"]["fits"]


def test_display_blocks_are_ignored_by_the_computation():
    """« Curseurs » et « Scope » montrent sans calculer, dehors comme dans un bloc composé."""
    extra = [n("n8", "sliders", "Curseurs", vars=["g"]), n("n9", "scope", "Scope", view="y")]
    data = project()
    want = Graph(data).summaries()
    inner = {**AMP, "nodes": [*AMP["nodes"], *extra], "edges": [*AMP["edges"], e("n2", "n9")]}
    data = {**data, "nodes": [*data["nodes"], *extra], "edges": [*data["edges"], {**e("n2", "n9", out=1), "slot": 3}], "custom": {"bloc:amp": inner}}
    g = Graph(data)
    got = g.summaries()
    assert set(got) == set(want) and got["n3"]["mean"] == want["n3"]["mean"]
    assert "Scope" not in g.names() and "scope" not in g.to_python()
