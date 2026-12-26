"""Ce que l'interface demande au moteur, sans dépendre d'un serveur : utilisé par
`server.py` en local, et par Pyodide dans la version web (voir tools/build_site.py)."""
from __future__ import annotations

import base64
import hashlib
import json

import numpy as np

from .blocks import catalog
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


def evaluate(body, file):
    graph = Graph(body["graph"])
    # Un brouillon suffit pendant qu'on modifie ; le calcul complet suit.
    out = graph.summaries(n_samples=DRAFT_SAMPLES if body.get("draft") else DEFAULT_SAMPLES)
    q = body.get("query")
    if q and "quantiles" in out.get(q["node"], {}):
        law, x = graph.laws[q["node"]], float(q["x"])
        out[q["node"]]["query"] = {"x": x, "le": float(law.cdf(x)), "ge": law.sf_ge(x)}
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
    return run(Graph(body["graph"]), body["node"], body["variable"], body["target"])


def sweep(body):
    from .sweep import sweep as run
    return {"rows": run(Graph(body["graph"]), body["nodes"], body["points"])}


def learn(body):
    """Cherche la règle d'une forme que le moteur ne connaît pas encore."""
    from . import rules
    learned = rules.learn(str(body["key"]), body["values"]) is not None
    return {"learned": learned, "push": learned and rules.store == rules.SHIPPED}


def derive(body):
    """Calcul développé d'un bloc, étape par étape."""
    from .derivation import derive as run
    return run(Graph(body["graph"]).variable(body["node"]))


def project(file, graph=None):
    from .examples import EXAMPLES
    from .usages import PROJECTS, TRADES
    examples = [e | {"graph": e["graph"] or SNR_EXAMPLE} for e in EXAMPLES]
    return {"file": file, "graph": graph or EXAMPLE, "blocks": catalog(), "examples": examples, "trades": TRADES, "projects": PROJECTS}


def handle_json(path, text):
    """Point d'entrée de la version web : JSON (ou CSV) en texte, erreurs comprises."""
    body = json.loads(text)
    try:
        if path == "/api/sample":
            return json.dumps({"ok": sample(body)})
        out = {"/api/matrix": read_matrix, "/api/solve": solve, "/api/sweep": sweep, "/api/learn": learn, "/api/derive": derive, "/api/fit": fit}.get(path, lambda b: evaluate(b, "projet.json"))(body)
        return json.dumps({"ok": out}, allow_nan=False)
    except (ValueError, KeyError, TypeError) as e:
        return json.dumps({"error": str(e) or "Requête invalide."})
