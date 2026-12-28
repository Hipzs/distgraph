"""Ce que l'interface demande au moteur, sans dépendre d'un serveur : utilisé par
`server.py` en local, et par Pyodide dans la version web (voir tools/build_site.py)."""
from __future__ import annotations

import base64
import hashlib
import json
import re

import numpy as np

from .blocks import catalog
from . import units
from .engine import DEFAULT_SAMPLES
from .graph import MAX_DIM, Graph
from .matrices import check_covariance, parse_matrix

DRAFT_SAMPLES = 20_000

EXAMPLE = {
    "nodes": [
        {"id": "n1", "type": "die", "name": "Dé", "x": 40, "y": 60, "params": {"sides": 6}},
        {"id": "n2", "type": "repeat", "name": "4 dés, garder 3", "x": 330, "y": 40,
         "params": {"n": 4, "agg": "sum_top", "k": 3}},
        {"id": "n3", "type": "normal", "name": "Adversaire", "x": 40, "y": 400,
         "params": {"mu": 11, "sigma": 2.5}},
        {"id": "n4", "type": "compare", "name": "Victoire", "x": 620, "y": 250, "params": {"op": ">"}},
    ],
    "edges": [{"from": "n1", "to": "n2", "port": 0}, {"from": "n2", "to": "n4", "port": 0},
              {"from": "n3", "to": "n4", "port": 1}],
}

DETECTION = {
    "variables": [{"name": "A", "value": 2}, {"name": "sigma", "value": 1}, {"name": "Pfa", "value": 0.001}],
    "nodes": [
        {"id": "n1", "type": "modulus", "name": "Signal", "x": 40, "y": 40, "params": {"radius": "A"}},
        {"id": "n2", "type": "complex_normal", "name": "Bruit", "x": 40, "y": 420, "params": {"var": "sigma^2"}},
        {"id": "n3", "type": "add", "name": "Signal + bruit", "x": 340, "y": 40, "params": {}},
        {"id": "n4", "type": "apply", "name": "Puissance avec signal", "x": 640, "y": 40, "params": {"f": "abs2"}},
        {"id": "n5", "type": "apply", "name": "Puissance du bruit", "x": 640, "y": 420, "params": {"f": "abs2"}},
        {"id": "n6", "type": "detect", "name": "Détection", "x": 940, "y": 220, "params": {"pfa": "Pfa"}},
    ],
    "edges": [{"from": "n1", "to": "n3", "port": 0}, {"from": "n2", "to": "n3", "port": 0},
              {"from": "n3", "to": "n4", "port": 0}, {"from": "n2", "to": "n5", "port": 0},
              {"from": "n5", "to": "n6", "port": 0}, {"from": "n4", "to": "n6", "port": 1}],
}

# Le même test, réglé par le SNR en dB, avec la courbe de Pd selon le SNR : l'exemple proposé par l'interface.
SNR_EXAMPLE = {
    "variables": [{"name": "SNR", "value": 10}, *DETECTION["variables"][1:]],
    "nodes": [{**n, "params": {"radius": "sigma*10^(SNR/20)"}} if n["id"] == "n1" else n for n in DETECTION["nodes"]]
    + [{"id": "n7", "type": "curve", "name": "Pd selon le SNR", "x": 1240, "y": 120,
        "params": {"x": "SNR", "from": -5, "to": 20, "by": "Pfa", "values": "0,1 ; 0,01 ; 0,001"}}],
    "edges": [*DETECTION["edges"], {"from": "n6", "to": "n7", "port": 0, "slot": 0}],
}


def evaluate(body, file, emit=None):
    graph = Graph(body["graph"])
    # Un brouillon suffit pendant qu'on modifie ; le calcul complet suit.
    seed, draws = _settings(graph)
    out = graph.summaries(emit, bool(body.get("plain")), n_samples=min(DRAFT_SAMPLES, draws) if body.get("draft") else draws, seed=seed)
    q = body.get("query")
    if q and "quantiles" in out.get(q["node"], {}):
        law, x = graph.laws[q["node"]], float(q["x"])
        out[q["node"]]["query"] = {"x": x, "le": float(law.cdf(x)), "ge": law.sf_ge(x), "gt": float(law.sf(x)), "lt": 1 - law.sf_ge(x)}
    return {"results": out, "python": graph.to_python(file)}


def read_matrix(body):
    """Fichier importé -> matrice prête à ranger dans le projet."""
    m = parse_matrix(base64.b64decode(body["data"]), str(body.get("name", "")))
    if max(m.shape) > MAX_DIM:
        raise ValueError(f"Au plus {MAX_DIM} éléments ici (reçu : {m.shape[0]} × {m.shape[1]}).")
    check_covariance(m, True)
    out = {"re": m.real.tolist()}
    if np.iscomplexobj(m) and m.imag.any():
        out["im"] = m.imag.tolist()
    key = "m" + hashlib.sha256(json.dumps(out).encode()).hexdigest()[:12]
    return {"key": key, "matrix": out, "size": len(m), "complex": "im" in out}


def sample(body):
    return Graph(body["graph"]).sample_csv(body["nodes"], int(body["n"]), body.get("seed"))


def fit(body):
    """Mesures importées -> lois du catalogue qui leur ressemblent, de la meilleure à la moins bonne."""
    from .fit import fit as run
    return run(body["text"], body.get("column"))


def solve(body):
    from .solve import solve as run
    if isinstance(body["variable"], list):
        from .solve import solve_all
        return {"all": solve_all(Graph(body["graph"]), body["node"], body["variable"], body["target"], body.get("stat", "mean"), body.get("level"))}
    return run(Graph(body["graph"]), body["node"], body["variable"], body["target"], stat=body.get("stat", "mean"), level=body.get("level"))


def influence(body):
    from .analysis import influence as run
    return run(Graph(body["graph"]), body["node"])


def ignorance(body):
    from .analysis import ignorance as run
    return run(Graph(body["graph"]), body["node"])


def proof(body):
    from .analysis import proof as run
    graph = Graph(body["graph"])
    return run(graph, *_settings(graph))


def optimize(body):
    from .optimize import optimize as run
    return run(Graph(body["graph"]), body["knobs"], body["goal"], body.get("limit"))


def export(body):
    """Les chiffres (CSV, Python, Excel) ou le document LaTeX du projet."""
    from .export import export as run
    graph = Graph(body["graph"])
    return run(graph, body["kind"], *_settings(graph), title=re.sub(r"[^\w-]+", "_", str(body.get("title") or "projet"))[:60])


def table(body):
    """Un classeur Excel choisi par la personne."""
    from .export import read_table
    return read_table(base64.b64decode(body["data"]), body.get("sheet"))


def _settings(graph):
    """Graine et nombre de tirages choisis dans le projet."""
    seed, draws = int(graph.data.get("seed") or 0), int(graph.data.get("draws") or DEFAULT_SAMPLES)
    if not 0 <= seed < 2 ** 32 or not 10_000 <= draws <= 2_000_000:
        raise ValueError("Graine : un entier positif. Tirages : de 10 000 à 2 000 000.")
    return seed, draws


def sweep(body):
    from .sweep import sweep as run
    return {"rows": run(Graph(body["graph"]), body["nodes"], body["points"], more=bool(body.get("more")))}


def learn(body):
    """Cherche la règle d'une forme que le moteur ne connaît pas encore."""
    from . import rules
    learned = rules.learn(str(body["key"]), body["values"]) is not None
    return {"learned": learned, "push": learned and rules.store == rules.SHIPPED}


def derive(body):
    """Calcul développé d'un bloc, étape par étape."""
    from .derivation import derive as run
    graph, i = Graph(body["graph"]), body["node"]
    out = run(graph.variable(i))
    node = graph.nodes.get(i, {})
    wires = [graph.wires[i].get(port, []) for port in (0, 1)] if node.get("type") == "compare" else [[], []]
    if all(wires):          # le développement écrit X et Y ; les ports s'appellent A et B
        ports = [f"l'entrée {p} (« {graph.nodes[w[0]]['name']} »)" for p, w in zip("AB", wires) if w[0] in graph.nodes]
        if str(node.get("params", {}).get("op", ">")).startswith("<"):
            ports.reverse()
        if len(ports) == 2:
            out["steps"].insert(0, {"title": "Les lettres", "text": f"X est {ports[0]}, Y est {ports[1]}.", "lines": []})
    return out


def recipe(body):
    """Le même bloc, refait avec des blocs de base."""
    from .recipes import build
    return build(body["graph"], body["node"])


def project(file, graph=None):
    from .examples import EXAMPLES
    from .exercises import EXERCISES, LEVELS
    from .usages import PROJECTS, TRADES
    examples = [e | {"graph": e["graph"] or SNR_EXAMPLE} for e in EXAMPLES]
    return {"file": file, "graph": graph or EXAMPLE, "blocks": catalog(), "examples": examples, "trades": TRADES, "projects": PROJECTS, "exercises": EXERCISES, "levels": LEVELS, "units": units.table()}


# Une seule liste, pour le serveur local et pour le site web.
ROUTES = {f"/api/{name}": f for name, f in {"matrix": read_matrix, "solve": solve, "sweep": sweep, "learn": learn, "derive": derive, "fit": fit,
                                            "influence": influence, "ignorance": ignorance, "proof": proof, "optimize": optimize, "export": export, "table": table, "recipe": recipe}.items()}


def handle_json(path, text, emit=None):
    """Point d'entrée de la version web : JSON (ou CSV) en texte, erreurs comprises.
    `emit(texte)` reçoit l'aperçu de chaque bloc pendant le calcul."""
    body = json.loads(text)
    part = lambda i, r: emit(json.dumps({i: r}, allow_nan=False))
    try:
        if path == "/api/sample":
            return json.dumps({"ok": sample(body)})
        out = ROUTES.get(path, lambda b: evaluate(b, "projet.json", part if emit else None))(body)
        return json.dumps({"ok": out}, allow_nan=False)
    except (ValueError, KeyError, TypeError) as e:
        return json.dumps({"error": str(e) or "Requête invalide."})
