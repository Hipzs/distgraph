"""Unités, exports (CSV, Python, Excel, LaTeX) et lecture d'un classeur."""
import base64
import csv
import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from distgraph import api, units
from distgraph.export import HEAD, laws_in, read_xlsx, write_xlsx
from distgraph.graph import Graph
from distgraph.solve import solve
from distgraph.usages import PROJECTS


def make(nodes, wires="", variables=()):
    return {"nodes": [{"id": i, "type": t, "name": i, "params": p} for i, t, p in nodes],
            "edges": [{"from": w.split(">")[0], "to": w.split(">")[1].split(":")[0], "port": int((w + ":0").split(":")[1])} for w in wires.split()], "variables": list(variables)}


OHM = [{"name": "R", "value": 50, "unit": "ohm"}]
VOLTS, METRES = ("v", "normal", {"mu": "5 mV", "sigma": "0,2 mV"}), ("d", "normal", {"mu": "3 km", "sigma": "10 m"})


@pytest.mark.parametrize("text, value, name", [("5 mV", .005, "V"), ("3,5 km", 3500, "m"), ("36 km/h", 10, "m/s"), ("2 kN*m", 2000, "J"), ("9.81 m/s²", 9.81, "m/s²"), ("1e3 µs", 1e-3, "s"), ("50 %", .5, ""),
                                               ("2 kWh", 7.2e6, "J"), ("10 min", 600, "s"), ("4 V^2", 4, "V²"), ("180 °", 3.141592653589793, "")])
def test_quantities(text, value, name):
    got = units.quantity(text)
    assert got[0] == pytest.approx(value) and units.name(got[1]) == name


def test_not_quantities():
    assert units.quantity("2*sigma") is None and units.quantity("5 truc") is None and units.quantity("sigma") is None and units.quantity(3) is None
    with pytest.raises(ValueError, match="kelvins"):
        units.quantity("20 °C")


def test_units_follow_the_calculation():
    s = Graph(make([VOLTS, METRES, ("p", "formula", {"formula": "A^2/R"}), ("q", "div", {}), ("m", "mul", {}), ("r", "formula", {"formula": "sqrt(A^2)"}), ("c", "compare", {"value": "4 mV"}), ("n", "repeat", {"n": 4})],
                   "v>p v>q:0 d>q:1 v>m d>m v>r v>c v>n", OHM)).summaries()
    assert {k: r.get("unit") for k, r in s.items()} == {"v": "V", "d": "m", "p": "W", "q": "V/m", "m": "V·m", "r": "V", "c": None, "n": "V"}
    assert s["p"]["mean"] == pytest.approx((.005 ** 2 + .0002 ** 2) / 50)


@pytest.mark.parametrize("nodes, wires, wrong", [
    ([VOLTS, METRES, ("s", "add", {})], "v>s d>s", "V et m ne s'additionnent pas"),
    ([VOLTS, ("s", "compare", {"value": "4 m"})], "v>s", "V et m ne se comparent pas"),
    ([VOLTS, ("s", "formula", {"formula": "exp(A)"})], "v>s", "sans unité"),
    ([VOLTS, ("s", "affine", {"a": 2, "b": "1 A"})], "v>s", "V et A"),
    ([("s", "normal", {"mu": "1 V", "sigma": "1 A"})], "", "V et A"),
    ([("s", "gamma", {"shape": "2 m"})], "", "pas d'unité"),
])
def test_wrong_units_are_refused(nodes, wires, wrong):
    assert wrong in Graph(make(nodes, wires)).summaries()["s"]["error"]


def test_numbers_without_unit_stay_free_and_scripts_run():
    g = Graph(make([VOLTS, ("s", "affine", {"a": 3, "b": 1})], "v>s", OHM))
    assert g.summaries()["s"]["unit"] == "V"
    scope = {}
    exec(g.to_python(), scope)
    assert scope["v"].mean() == pytest.approx(.005)
    assert solve(g, "v", "v/mu", .006)["value"] == pytest.approx(.006)
    with pytest.raises(ValueError, match="Unité inconnue"):
        Graph(make([VOLTS], "", [{"name": "R", "value": 1, "unit": "truc"}]))


@pytest.mark.skipif(not shutil.which("node"), reason="node absent")
def test_the_interface_reads_units_the_same_way():
    texts = ["mV", "km/h", "m/s²", "kN*m", "V^2", "µs", "ohm", "€/h", "min", "truc", "kWh", "1", "%"]
    script = f"import * as u from {json.dumps((Path(__file__).parents[1] / 'src/distgraph/static/units.js').as_uri())}; u.setTable({json.dumps(units.table())}); console.log(JSON.stringify({json.dumps(texts)}.map(t => u.scaleOf(t))))"
    out = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True).stdout)
    for t, js in zip(texts, out):
        py = units.unit(t)
        assert (js is None and py is None) or js == pytest.approx(py[0], rel=1e-12), t


PROJECT = make([VOLTS, ("w", "weibull", {"shape": 2, "scale": 10}), ("n", "poisson", {"lam": 3}), ("k", "k_law", {}), ("s", "losses", {}), ("z", "complex_normal", {}), ("=x", "vector", {"n": 2})], "n>s:0 w>s:1", OHM)


def test_figures_as_csv_and_python():
    rows = list(csv.reader(io.StringIO(api.export({"graph": PROJECT, "kind": "csv_en"})["text"])))
    by = {r[0]: r for r in rows}
    assert by["w"][4] == str(Graph(PROJECT)["w"].mean()) and by["v"][3] == "V" and by["s"][2] == "simulation" and "z (réel)" in by and "'=x[1] (réel)" in by
    french = api.export({"graph": PROJECT, "kind": "csv"})["text"]
    assert french.startswith("\ufeffBloc;Type") and "0,005" in french
    scope = {}
    exec(api.export({"graph": PROJECT, "kind": "python"})["text"], scope)
    assert scope["resultats"]["v"]["moyenne"] == .005


def test_workbook_can_be_read_back():
    raw = base64.b64decode(api.export({"graph": PROJECT, "kind": "xlsx"})["data"])
    book = read_xlsx(raw)
    assert book["Résultats"][0] == HEAD and len(book["Quantiles"]) == 1001 and len(book["Tirages"]) == 2001
    laws = {l["name"]: l for l in api.table({"data": base64.b64encode(raw).decode()})["laws"]}
    assert laws["w"] == {"name": "w", "type": "weibull", "params": {"shape": 2.0, "scale": 10.0}} and laws["v"]["params"] == {"mu": .005, "sigma": .0002}
    drawn = {l["name"]: l for l in laws_in(book["Quantiles"])}["w"]
    s = Graph({"nodes": [{"id": "a", "type": "drawn", "name": "a", "params": drawn["params"]}]}).summaries()["a"]
    assert s["mean"] == pytest.approx(Graph(PROJECT)["w"].mean(), rel=.01)


def test_tables_written_by_someone_else():
    raw = write_xlsx({"Mes lois": [["Nom", "Loi", "Moyenne", "Écart-type"], ["poids", "normale", 70, 12], ["?", "inconnue", 1, 1]], "Autre": [["x"], [1.5], [2]]})
    out = api.table({"data": base64.b64encode(raw).decode()})
    assert out["laws"] == [{"name": "poids", "type": "normal", "params": {"mu": 70.0, "sigma": 12.0}}]
    assert api.table({"data": base64.b64encode(raw).decode(), "sheet": "Autre"})["text"] == "x\n1.5\n2.0"
    with pytest.raises(ValueError, match="Excel"):
        read_xlsx(b"rien")


def test_document_develops_the_calculation():
    from distgraph.document import document
    tex = document(Graph(make([("a", "uniform", {}), ("b", "uniform", {}), ("m", "max", {})], "a>m b>m")), budget=15)
    assert "étape par étape" in tex and "accord" in tex


def test_document_escapes_names_and_balances():
    g = json.loads(json.dumps(PROJECT))
    g["nodes"] = [n for n in g["nodes"] if n["id"] in "vwz"]
    g["edges"] = []
    g["nodes"][1]["name"] = r"\input{secret} 100 % & _x_ ≤ 漢"
    tex = api.export({"graph": g, "kind": "tex"})["text"]
    assert r"\input{secret}" not in tex and r"\textbackslash{}input\{secret\} 100 \% \& \_x\_" in tex
    assert tex.count(r"\begin{") == tex.count(r"\end{") and tex.rstrip().endswith(r"\end{document}")


@pytest.mark.parametrize("p", [p for p in PROJECTS if p["graph"]], ids=lambda p: p["id"])
def test_a_document_for_every_project(p):
    from distgraph.document import document
    tex = document(Graph(p["graph"]), draws=10_000, budget=0)
    assert not re.search(r"\bnan\b|\bNone\b", tex) and tex.count("$") % 2 == 0
