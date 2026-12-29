"""Les « boutons » d'un projet : une variable, ou un réglage écrit dans un bloc (« n3/sigma »), et le chiffre qu'on lit au bout."""
from __future__ import annotations

import math

import numpy as np

from .blocks import BLOCKS
from .composite import is_custom
from .units import quantity

STATS = {"mean": "𝔼", "std": "l'écart-type", "quantile": "le quantile", "below": "P(X ≤ x)", "above": "P(X ≥ x)"}


def statistic(law, kind="mean", at=None):
    """Un chiffre d'une loi : mean, std, quantile (at : probabilité), below ou above (at : valeur)."""
    if kind == "mean":
        return float(law.mean)
    if kind == "std":
        return float(law.std)
    if kind not in STATS:
        raise ValueError(f"Chiffre inconnu : « {kind} ».")
    if not isinstance(at, (int, float)) or not math.isfinite(at):
        raise ValueError("Écris un nombre pour ce chiffre : la probabilité du quantile, ou la valeur du seuil.")
    if kind == "quantile":
        if not 0 < at < 1:
            raise ValueError("Quantile : une probabilité entre 0 et 1.")
        return float(law.quantile(np.array(float(at))))
    return float(law.cdf(np.array(float(at)))) if kind == "below" else float(law.sf_ge(float(at)))


def read(graph, knob):
    """(valeur actuelle, entier ?) d'un bouton."""
    if knob in graph.variables:
        return graph.variables[knob], False
    node, _, param = str(knob).rpartition("/")
    if node not in graph.drawn:
        raise ValueError(f"Variable inconnue : « {knob} ».")
    n = graph.drawn[node]
    if is_custom(n):
        value, whole = n.get("params", {}).get(param), False
    else:
        p = next((p for p in BLOCKS[n["type"]].params if p.name == param and p.kind in ("int", "float")), None)
        if p is None:
            raise ValueError(f"Réglage inconnu : « {knob} ».")
        value, whole = n.get("params", {}).get(param, p.default), p.kind == "int"
    try:
        got = quantity(value)
        return got[0] if got else float(value), whole
    except (TypeError, ValueError):
        raise ValueError("Ce réglage contient une expression : cherche plutôt la variable qui y est écrite.") from None


def turned(graph, values):
    """Le même projet, avec d'autres valeurs : {bouton: valeur}."""
    data = {**graph.data, "variables": [{**v, "value": values.get(v["name"], v.get("value", 0))} for v in graph.data.get("variables", [])]}
    params = {}
    for k, v in values.items():
        if k not in graph.variables:
            node, _, param = k.rpartition("/")
            params.setdefault(node, {})[param] = v
    if params:
        data["nodes"] = [{**n, "params": {**n.get("params", {}), **params[n["id"]]}} if n["id"] in params else n for n in data["nodes"]]
    return type(graph)(data)


def real_number(rv):
    if rv.is_complex or rv.dim:
        raise ValueError("Choisis un bloc qui donne un nombre réel : un module, un élément ou un résumé.")
    return rv
