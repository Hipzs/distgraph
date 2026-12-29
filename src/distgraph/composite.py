"""Blocs composés : un bloc fait d'autres blocs, avec ses entrées, ses sorties et ses réglages.

Avant le calcul, chaque bloc composé est remplacé par son contenu. Le moteur ne voit que des blocs
simples : les résultats exacts, les formules et le script Python restent ceux du contenu.

Une définition, dans `projet["custom"]["bloc:xyz"]`, est un petit projet : `nodes`, `edges`, `variables`
(ses réglages et leurs valeurs par défaut), plus `label`, `help` et l'ordre des ports : `inputs` et
`outputs`, listes d'identifiants de blocs « Entrée » et « Sortie ». Un fil qui part d'une autre sortie
que la première porte son numéro : `{"from": …, "out": 1, …}`.
"""
from __future__ import annotations

import re

from .blocks import BLOCKS
from .units import quantity
from .variables import parse

PREFIX = "bloc:"
MAX_NODES = 2000
NAME = re.compile(r"[^\W\d]\w*")


def is_custom(node):
    return str(node.get("type")).startswith(PREFIX)


PANELS = {"sliders", "scope", "curve", "profile", "map"}       # blocs d'affichage de l'interface : ils montrent, sans rien calculer


def without_panels(nodes, edges):
    shown = {n["id"] for n in nodes if n.get("type") in PANELS}
    return [n for n in nodes if n["id"] not in shown], [e for e in edges if e["from"] not in shown and e["to"] not in shown]


def unfold(data):
    """Remplace chaque « Loi conditionnelle à un seuil » par les deux blocs qui font son calcul : X | condition garde
    son identifiant, et la condition elle-même devient sa deuxième sortie, « n5:1 »."""
    parts = [data, *(data.get("custom") or {}).values()]
    if not any(n.get("type") == "conditional" for d in parts for n in d.get("nodes", [])):
        return data

    def level(d):
        ours = {n["id"] for n in d.get("nodes", []) if n.get("type") == "conditional"}
        if not ours:
            return d
        wired = {(e["to"], int(e.get("port", 0))) for e in d.get("edges", [])}
        nodes, edges = [], []
        for n in d["nodes"]:
            if n["id"] not in ours:
                nodes.append(n)
                continue
            nodes += [{**n, "id": n["id"] + ":1", "type": "compare", "name": f"{n.get('name', '')} (condition)"}, {**n, "type": "given", "params": {}}]
            if (n["id"], 0) in wired:           # sans X, le bloc demande X et rien d'autre
                edges.append({"from": n["id"] + ":1", "to": n["id"], "port": 1})
        for e in d.get("edges", []):
            if e["from"] in ours and e.get("out"):
                e = {**{k: v for k, v in e.items() if k != "out"}, "from": e["from"] + ":1"}
            if e["to"] not in ours:
                edges.append(e)
                continue
            port, test = int(e.get("port", 0)), e["to"] + ":1"
            if port == 0:
                edges.append(e)
                if (e["to"], 1) not in wired:           # Y libre : la condition porte sur X lui-même
                    edges.append({**e, "to": test})
            else:
                edges.append({**e, "to": test, "port": port - 1})
        return {**d, "nodes": nodes, "edges": edges}
    out = level(data)
    if data.get("custom"):
        out = {**out, "custom": {k: level(d) for k, d in data["custom"].items()}}
    return out


class Flat:
    """`nodes` et `edges` sans bloc composé ; `ports` : "n5" ou "n5:1" -> bloc simple qui donne cette sortie."""

    def __init__(self, data):
        self.custom = data.get("custom") or {}
        self.nodes, self.edges, self.ports, self.problems = [], [], {}, {}
        self.count = 0
        top = _Level(self, data.get("nodes", []), data.get("edges", []))
        top.emit()
        self.inside = {}            # bloc composé -> préfixe de son contenu
        for i, child in top.children.items():
            for k in range(max(1, len(child.outputs))):
                self.ports[f"{i}:{k}" if k else i] = child.output(k)[0]
            self.inside[i] = child.prefix


class _Level:
    def __init__(self, flat, nodes, edges, prefix="", parent=None, holder=None, stack=()):
        self.flat, self.prefix, self.parent, self.holder = flat, prefix, parent, holder
        self.nodes, self.into, self.children = {}, {}, {}
        nodes, edges = without_panels(nodes, edges)
        for n in nodes:
            if n["id"] in self.nodes:
                raise ValueError(f"Identifiant en double : {n['id']!r}")
            self.nodes[n["id"]] = n
        flat.count += len(nodes)
        if flat.count > MAX_NODES:
            raise ValueError(f"Trop de blocs une fois les blocs composés dépliés (au plus {MAX_NODES}).")
        for e in edges:
            if e["from"] not in self.nodes or e["to"] not in self.nodes:
                raise ValueError("Un fil est relié à un bloc absent.")
            self.into.setdefault((e["to"], int(e.get("port", 0))), []).append((e["from"], int(e.get("out") or 0)))
        self.values = {}
        if holder is not None:
            d = flat.custom[holder["type"]]
            self.inputs, self.outputs = list(d.get("inputs", [])), list(d.get("outputs", []))
            given = holder.get("params", {})
            for v in d.get("variables", []):
                try:
                    value = parent.read(given.get(v["name"], v.get("value", 0)))
                    self.values[v["name"]] = got[0] if (got := quantity(value)) else value
                except ValueError as e:
                    self.values[v["name"]] = e
        for i, n in self.nodes.items():
            if not is_custom(n):
                continue
            d = flat.custom.get(n["type"])
            if d is None:
                raise ValueError(f"Bloc composé introuvable : {n.get('name') or n['type']}")
            if n["type"] in stack:
                raise ValueError(f"Le bloc « {d.get('label', '')} » se contient lui-même.")
            self.children[i] = _Level(flat, d.get("nodes", []), d.get("edges", []), f"{prefix}{i}/", self, n, (*stack, n["type"]))

    def read(self, raw):
        """Un réglage écrit avec ceux du bloc -> la même expression, avec les variables du projet."""
        if self.parent is None or not isinstance(raw, str) or quantity(raw):
            return raw

        def value(m):
            name = m[0]
            if name == "sqrt":
                return name
            if name not in self.values:
                raise ValueError(f"Réglage inconnu dans ce bloc : « {name} ».")
            if isinstance(self.values[name], ValueError):
                raise self.values[name]
            return f"({self.values[name]})"
        text = NAME.sub(value, raw)
        if set(NAME.findall(text)) <= {"sqrt", "e", "E"} and raw.strip():
            return float(parse(text, {}))           # plus aucune variable : un simple nombre
        return text

    def sources(self, node_id, out=0, depth=0):
        """Les blocs simples qui alimentent un fil partant de cette sortie."""
        if depth > MAX_NODES // 10:
            raise ValueError("Des blocs composés sont pris dans une boucle.")
        if node_id in self.children:
            return self.children[node_id].output(out, depth + 1)
        if self.parent and self.nodes[node_id].get("type") == "input" and node_id in self.inputs:
            wired = self.parent.into.get((self.holder["id"], self.inputs.index(node_id)))
            if wired:
                return [s for f, o in wired for s in self.parent.sources(f, o, depth + 1)]
        return [self.prefix + node_id]

    def output(self, k, depth=0):
        if k >= len(self.outputs) or self.outputs[k] not in self.nodes:
            lost = self.prefix + "?"
            if lost not in self.flat.problems:
                self.flat.problems[lost] = "Ce bloc n'a pas de sortie : ajoute-lui un bloc « Sortie »."
                self.flat.nodes.append({"id": lost, "type": "output", "name": self.holder.get("name", ""), "params": {}})
            return [lost]
        wired = self.into.get((self.outputs[k], 0))
        return self.sources(*wired[0], depth + 1) if wired else [self.prefix + self.outputs[k]]

    def emit(self):
        for child in self.children.values():
            child.emit()
        for i, n in self.nodes.items():
            if i in self.children:
                continue
            key = self.prefix + i
            if self.parent:
                if n["type"] == "input" and i in self.inputs:
                    if self.parent.into.get((self.holder["id"], self.inputs.index(i))):
                        continue
                    self.flat.problems[key] = f"Branche l'entrée « {n.get('name', '')} »."
                elif n["type"] == "output":
                    if self.into.get((i, 0)):
                        continue
                    self.flat.problems[key] = f"Rien n'est relié à la sortie « {n.get('name', '')} », à l'intérieur du bloc."
                params = dict(n.get("params", {}))
                for p in BLOCKS[n["type"]].params if n.get("type") in BLOCKS else []:
                    if p.kind == "formula" and p.name in params:
                        params[p.name] = NAME.sub(lambda m: f"({self.values[m[0]]})" if m[0] in self.values and not (m[0] in "ABCD" and self.into.get((i, "ABCD".index(m[0])))) and not isinstance(self.values[m[0]], ValueError) else m[0], str(params[p.name]))
                    if p.kind in ("int", "float") and p.name in params:
                        try:
                            params[p.name] = self.read(params[p.name])
                        except ValueError as e:
                            self.flat.problems[key] = str(e)
                n = {**n, "id": key, "name": f"{self.holder.get('name', '')} {n.get('name', '')}", "params": params}
            self.flat.nodes.append(n)
            for (to, port), wired in self.into.items():
                if to == i:
                    self.flat.edges += [{"from": s, "to": key, "port": port} for f, o in wired for s in self.sources(f, o)]
        if self.parent:
            # Le bloc simple qui donne la sortie prend le nom du bloc composé : le script Python se lit mieux.
            mine = {n["id"]: n for n in self.flat.nodes if n["id"].startswith(self.prefix)}
            for k in reversed(range(len(self.outputs))):
                n = mine.get(self.output(k)[0])
                if n:
                    n["name"] = self.holder.get("name", "") + (f" {self.nodes[self.outputs[k]].get('name', '')}" if k and self.outputs[k] in self.nodes else "")
